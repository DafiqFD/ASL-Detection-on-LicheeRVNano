#define LOG_TAG "SampleASL"
#define LOG_LEVEL LOG_LEVEL_INFO
#include "middleware_utils.h"
#include "sample_utils.h"
#include "vi_vo_utils.h"
#include <core/utils/vpss_helper.h>
#include <cvi_comm.h>
#include <sample_comm.h>
#include "cvi_tdl.h"
#include <core/object/cvtdl_object_types.h>
#include "cviruntime.h"
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>

#define SEQ_LEN  30
#define FPF      108   /* 84 xy + 24 extra features */
#define FPF_XY   84    /* 21 kp * 2 coords * 2 hands */
#define NUM_CLS  57

static const char *CN[NUM_CLS] = {
    "Hello","My","Name","Nice","Meet","You","Help",
    "GoodMorning","What","How","Fine","Eat","Burger",
    "Where","From","India","Indonesia","Yes","No","Bad",
    "0","1","2","3","4","5","6","7","8","9","10",
    "a","b","c","d","e","f","g","h","i","j","k","l","m",
    "n","o","p","q","r","s","t","u","v","w","x","y","z"
};

static volatile bool bExit = false;
static float g_buf[SEQ_LEN][FPF];
static int g_cnt = 0;
static CVI_MODEL_HANDLE asl_model = NULL;
static CVI_TENSOR *asl_inputs = NULL;
static CVI_TENSOR *asl_outputs = NULL;
static int32_t asl_input_num = 0;
static int32_t asl_output_num = 0;

/* Normalize 21 keypoints: wrist-relative + scale normalization */
static void norm_kp(float *xn, float *yn, float *out_xy) {
    float wx = xn[0], wy = yn[0];
    float c[21][2];
    float md = 0;
    for (int i = 0; i < 21; i++) {
        c[i][0] = xn[i] - wx;
        c[i][1] = yn[i] - wy;
    }
    for (int i = 0; i < 21; i++) {
        float d = sqrtf(c[i][0]*c[i][0] + c[i][1]*c[i][1]);
        if (d > md) md = d;
    }
    if (md > 0) {
        for (int i = 0; i < 21; i++) {
            c[i][0] /= md;
            c[i][1] /= md;
        }
    }
    for (int i = 0; i < 21; i++) {
        out_xy[i*2]   = c[i][0];
        out_xy[i*2+1] = c[i][1];
    }
}

/*
 * Compute 12 extra features per hand:
 * - 10 inter-keypoint distances between key landmark pairs
 * - 1 palm orientation (2D cross product of wrist vectors)
 * - 1 palm tilt angle (atan2 of wrist-to-middle-MCP)
 */
static void compute_extra(float *xy, float *extra) {
    /* xy is 42 floats: [x0,y0, x1,y1, ..., x20,y20] (normalized) */
    /* check if hand detected (not all zeros) */
    float sum = 0;
    for (int i = 0; i < 42; i++) sum += fabsf(xy[i]);
    if (sum < 1e-6f) {
        memset(extra, 0, 12 * sizeof(float));
        return;
    }

    /* key pairs for distance computation */
    static const int pairs[10][2] = {
        {4,8}, {4,12}, {4,16}, {4,20},
        {8,12}, {8,16}, {12,16}, {16,20},
        {0,9}, {0,12}
    };

    for (int p = 0; p < 10; p++) {
        int i = pairs[p][0], j = pairs[p][1];
        float dx = xy[i*2] - xy[j*2];
        float dy = xy[i*2+1] - xy[j*2+1];
        extra[p] = sqrtf(dx*dx + dy*dy);
    }

    /* palm orientation: 2D cross product of wrist->index_MCP and wrist->pinky_MCP */
    float v1x = xy[5*2]  - xy[0], v1y = xy[5*2+1]  - xy[1];
    float v2x = xy[17*2] - xy[0], v2y = xy[17*2+1] - xy[1];
    extra[10] = v1x * v2y - v1y * v2x;

    /* palm tilt: angle of wrist->middle_MCP */
    float palmx = xy[9*2] - xy[0], palmy = xy[9*2+1] - xy[1];
    extra[11] = atan2f(palmy, palmx);
}

/*
 * Extract 108 features from detected keypoints:
 * [left_xy(42) + right_xy(42) + left_extra(12) + right_extra(12)]
 */
static void ext_feat(cvtdl_handpose21_meta_ts *kp, float *feat) {
    memset(feat, 0, FPF * sizeof(float));

    float left_xy[42]  = {0};
    float right_xy[42] = {0};

    for (uint32_t i = 0; i < kp->size && i < 2; i++) {
        float xy[42];
        norm_kp(kp->info[i].xn, kp->info[i].yn, xy);

        float cx = kp->info[i].bbox_x + kp->info[i].bbox_w / 2.0f;
        if (cx < (float)kp->width / 2.0f) {
            memcpy(right_xy, xy, 42 * sizeof(float));
        } else {
            memcpy(left_xy, xy, 42 * sizeof(float));
        }
    }

    /* layout: [right_xy(42) | left_xy(42) | right_extra(12) | left_extra(12)] */
    memcpy(&feat[0],  right_xy, 42 * sizeof(float));
    memcpy(&feat[42], left_xy,  42 * sizeof(float));

    float right_extra[12], left_extra[12];
    compute_extra(right_xy, right_extra);
    compute_extra(left_xy,  left_extra);

    memcpy(&feat[84], right_extra, 12 * sizeof(float));
    memcpy(&feat[96], left_extra,  12 * sizeof(float));
}

static int run_asl_classify(void) {
    if (g_cnt < SEQ_LEN) return -1;

    float *input_ptr = (float *)CVI_NN_TensorPtr(&asl_inputs[0]);
    if (!input_ptr) { printf("No input ptr\n"); return -1; }
    memcpy(input_ptr, g_buf, SEQ_LEN * FPF * sizeof(float));

    CVI_RC rc = CVI_NN_Forward(asl_model, asl_inputs, asl_input_num,
                               asl_outputs, asl_output_num);
    if (rc != 0) { printf("Forward fail: %d\n", rc); return -1; }

    float *output_ptr = (float *)CVI_NN_TensorPtr(&asl_outputs[0]);
    if (!output_ptr) { printf("No output ptr\n"); return -1; }

    int out_count = (int)CVI_NN_TensorCount(&asl_outputs[0]);
    int best_idx = 0;
    float best_val = output_ptr[0];
    for (int i = 1; i < out_count && i < NUM_CLS; i++) {
        if (output_ptr[i] > best_val) {
            best_val = output_ptr[i];
            best_idx = i;
        }
    }
    if (best_idx < NUM_CLS) {
        printf(">>> ASL: %s (%.1f%%)\n", CN[best_idx], best_val * 100.0f);
    }
    return best_idx;
}

static void sig_h(CVI_S32 s) {
    signal(SIGINT, SIG_IGN);
    signal(SIGTERM, SIG_IGN);
    if (s == SIGINT || s == SIGTERM) bExit = true;
}

void *run_tdl(void *args) {
    cvitdl_handle_t h = (cvitdl_handle_t)args;
    VIDEO_FRAME_INFO_S f;
    cvtdl_object_t det = {0};
    cvtdl_handpose21_meta_ts kp = {0};
    CVI_S32 r;
    int fc = 0;
    printf("Enter ASL thread\n");
    while (!bExit) {
        r = CVI_VPSS_GetChnFrame(0, VPSS_CHN1, &f, 2000);
        if (r != CVI_SUCCESS) continue;
        memset(&det, 0, sizeof(det));
        r = CVI_TDL_Detection(h, &f, CVI_TDL_SUPPORTED_MODEL_HAND_DETECTION, &det);
        if (r != CVI_TDL_SUCCESS) { goto rel; }
        if (det.size > 0) {
            memset(&kp, 0, sizeof(kp));
            kp.width  = f.stVFrame.u32Width;
            kp.height = f.stVFrame.u32Height;
            kp.size   = det.size > 2 ? 2 : det.size;
            kp.info   = (cvtdl_handpose21_meta_t *)malloc(
                kp.size * sizeof(cvtdl_handpose21_meta_t));
            memset(kp.info, 0, kp.size * sizeof(cvtdl_handpose21_meta_t));
            for (uint32_t i = 0; i < kp.size; i++) {
                kp.info[i].bbox_x = det.info[i].bbox.x1;
                kp.info[i].bbox_y = det.info[i].bbox.y1;
                kp.info[i].bbox_w = det.info[i].bbox.x2 - det.info[i].bbox.x1;
                kp.info[i].bbox_h = det.info[i].bbox.y2 - det.info[i].bbox.y1;
            }
            r = CVI_TDL_HandKeypoint(h, &f, &kp);
            if (r != CVI_TDL_SUCCESS) { goto fd; }

            float feat[FPF];
            ext_feat(&kp, feat);

            if (g_cnt >= SEQ_LEN) {
                memmove(g_buf[0], g_buf[1], (SEQ_LEN-1)*FPF*sizeof(float));
                memcpy(g_buf[SEQ_LEN-1], feat, FPF*sizeof(float));
            } else {
                memcpy(g_buf[g_cnt], feat, FPF*sizeof(float));
                g_cnt++;
            }
            fc++;

            if (g_cnt >= SEQ_LEN && fc % 10 == 0) {
                run_asl_classify();
            } else if (g_cnt < SEQ_LEN) {
                printf("[F%d] hands=%d buf=%d/%d\n",
                       fc, det.size, g_cnt, SEQ_LEN);
            }

            CVI_TDL_FreeHandPoses(&kp);
            if (kp.info) { free(kp.info); kp.info = NULL; }
        }
        fd: CVI_TDL_Free(&det);
        rel: CVI_VPSS_ReleaseChnFrame(0, VPSS_CHN1, &f);
    }
    printf("Exit ASL thread\n");
    pthread_exit(NULL);
}

int main(int argc, char *argv[]) {
    if (argc != 4) {
        printf("Usage: %s DET_MODEL KP_MODEL ASL_MODEL\n", argv[0]);
        return -1;
    }
    signal(SIGINT, sig_h);
    signal(SIGTERM, sig_h);

    SAMPLE_TDL_MW_CONFIG_S mc = {0};
    CVI_S32 r = SAMPLE_TDL_Get_VI_Config(&mc.stViConfig);
    if (r != CVI_SUCCESS || mc.stViConfig.s32WorkingViNum <= 0) {
        printf("No sensor\n"); return -1;
    }
    PIC_SIZE_E ps;
    r = SAMPLE_COMM_VI_GetSizeBySensor(
        mc.stViConfig.astViInfo[0].stSnsInfo.enSnsType, &ps);
    if (r != CVI_SUCCESS) return -1;
    SIZE_S ss;
    r = SAMPLE_COMM_SYS_GetPicSize(ps, &ss);
    if (r != CVI_SUCCESS) return -1;

    SIZE_S vs = {.u32Width = 1280, .u32Height = 720};
    mc.stVBPoolConfig.u32VBPoolCount = 3;
    mc.stVBPoolConfig.astVBPoolSetup[0].enFormat = VI_PIXEL_FORMAT;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32BlkCount = 5;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32Height = ss.u32Height;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32Width = ss.u32Width;
    mc.stVBPoolConfig.astVBPoolSetup[0].bBind = true;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32VpssChnBinding = VPSS_CHN0;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32VpssGrpBinding = 0;
    mc.stVBPoolConfig.astVBPoolSetup[1].enFormat = VI_PIXEL_FORMAT;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32BlkCount = 5;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32Height = vs.u32Height;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32Width = vs.u32Width;
    mc.stVBPoolConfig.astVBPoolSetup[1].bBind = true;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32VpssChnBinding = VPSS_CHN1;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32VpssGrpBinding = 0;
    mc.stVBPoolConfig.astVBPoolSetup[2].enFormat = PIXEL_FORMAT_BGR_888_PLANAR;
    mc.stVBPoolConfig.astVBPoolSetup[2].u32BlkCount = 3;
    mc.stVBPoolConfig.astVBPoolSetup[2].u32Height = 720;
    mc.stVBPoolConfig.astVBPoolSetup[2].u32Width = 1280;
    mc.stVBPoolConfig.astVBPoolSetup[2].bBind = false;
    mc.stVPSSPoolConfig.u32VpssGrpCount = 1;
    mc.stVPSSPoolConfig.stVpssMode.aenInput[0] = VPSS_INPUT_MEM;
    mc.stVPSSPoolConfig.stVpssMode.enMode = VPSS_MODE_DUAL;
    mc.stVPSSPoolConfig.stVpssMode.ViPipe[0] = 0;
    mc.stVPSSPoolConfig.stVpssMode.aenInput[1] = VPSS_INPUT_ISP;
    mc.stVPSSPoolConfig.stVpssMode.ViPipe[1] = 0;
    SAMPLE_TDL_VPSS_CONFIG_S *vc = &mc.stVPSSPoolConfig.astVpssConfig[0];
    vc->bBindVI = true;
    VPSS_GRP_DEFAULT_HELPER2(&vc->stVpssGrpAttr,
        ss.u32Width, ss.u32Height, VI_PIXEL_FORMAT, 1);
    vc->u32ChnCount = 2;
    vc->u32ChnBindVI = 0;
    VPSS_CHN_DEFAULT_HELPER(&vc->astVpssChnAttr[0],
        vs.u32Width, vs.u32Height, VI_PIXEL_FORMAT, true);
    VPSS_CHN_DEFAULT_HELPER(&vc->astVpssChnAttr[1],
        vs.u32Width, vs.u32Height, VI_PIXEL_FORMAT, true);
    SAMPLE_TDL_Get_Input_Config(&mc.stVencConfig.stChnInputCfg);
    mc.stVencConfig.u32FrameWidth = vs.u32Width;
    mc.stVencConfig.u32FrameHeight = vs.u32Height;
    SAMPLE_TDL_Get_RTSP_Config(&mc.stRTSPConfig.stRTSPConfig);

    SAMPLE_TDL_MW_CONTEXT ctx = {0};
    r = SAMPLE_TDL_Init_WM(&mc, &ctx);
    if (r != CVI_SUCCESS) { printf("MW fail %x\n", r); return -1; }

    cvitdl_handle_t th = NULL;
    GOTO_IF_FAILED(CVI_TDL_CreateHandle2(&th, 1, 0), r, f2);
    GOTO_IF_FAILED(CVI_TDL_SetVBPool(th, 0, 2), r, f1);
    CVI_TDL_SetVpssTimeout(th, 1000);

    printf("Loading hand detection...\n");
    GOTO_IF_FAILED(CVI_TDL_OpenModel(th,
        CVI_TDL_SUPPORTED_MODEL_HAND_DETECTION, argv[1]), r, f1);
    printf("Loading hand keypoint...\n");
    GOTO_IF_FAILED(CVI_TDL_OpenModel(th,
        CVI_TDL_SUPPORTED_MODEL_HAND_KEYPOINT, argv[2]), r, f1);

    printf("Loading ASL model: %s\n", argv[3]);
    CVI_RC rc = CVI_NN_RegisterModel(argv[3], &asl_model);
    if (rc != 0) { printf("Failed to register ASL model: %d\n", rc); goto f1; }

    rc = CVI_NN_GetInputOutputTensors(asl_model, &asl_inputs, &asl_input_num,
                                      &asl_outputs, &asl_output_num);
    if (rc != 0) {
        printf("Failed to get tensors: %d\n", rc);
        CVI_NN_CleanupModel(asl_model);
        goto f1;
    }

    printf("ASL model loaded: %d inputs, %d outputs\n", asl_input_num, asl_output_num);
    CVI_SHAPE in_shape = CVI_NN_TensorShape(&asl_inputs[0]);
    printf("  Input:  [%d,%d,%d,%d]\n",
           in_shape.dim[0], in_shape.dim[1], in_shape.dim[2], in_shape.dim[3]);
    CVI_SHAPE out_shape = CVI_NN_TensorShape(&asl_outputs[0]);
    printf("  Output: [%d,%d,%d,%d] (%d classes)\n",
           out_shape.dim[0], out_shape.dim[1], out_shape.dim[2], out_shape.dim[3],
           (int)CVI_NN_TensorCount(&asl_outputs[0]));

    printf("\n=== ASL Detection Started (%d classes) ===\n", NUM_CLS);
    printf("Features per frame: %d (84 xy + 24 extra)\n", FPF);
    printf("Show hand to camera. Collecting %d frames.\n\n", SEQ_LEN);

    memset(g_buf, 0, sizeof(g_buf));
    g_cnt = 0;

    pthread_t t;
    pthread_create(&t, NULL, run_tdl, th);
    pthread_join(t, NULL);

    CVI_NN_CleanupModel(asl_model);
    f1: CVI_TDL_DestroyHandle(th);
    f2: SAMPLE_TDL_Destroy_MW(&ctx);
    return 0;
}
