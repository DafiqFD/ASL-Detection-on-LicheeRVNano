/*
 * sample_asl_xyz.c  —  ASL detection using Sipeed hand_landmarks.cvimodel
 *
 * Pipeline:
 *   YOLOv8n hand detector  (INT8, existing)
 *   hand_landmarks.cvimodel (BF16, new — MediaPipe 21×xyz + handedness)
 *   Conv1D ASL classifier  (BF16, retrained on 150 features)
 *
 * Feature layout per frame (FPF = 150):
 *   [lh_xyz(63) | rh_xyz(63) | lh_extra(12) | rh_extra(12)]
 *   where xyz = 21 landmarks × 3 coords, wrist-relative + scale-normalised
 *
 * Build (same Makefile as before, just swap source file):
 *   make TARGET=sample_asl_xyz
 *
 * Run:
 *   ./sample_asl_xyz  DET_MODEL  LANDMARKS_MODEL  ASL_MODEL
 *   e.g.
 *   ./sample_asl_xyz \
 *     /root/models/hand_detection_yolov8n_mv3_050_INT8_cv181x.cvimodel \
 *     /root/models/hand_landmarks.cvimodel \
 *     /root/models/asl_xyz_150_bf16.cvimodel
 */

#define LOG_TAG   "SampleASL_XYZ"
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
#include <cvi_sys.h>

#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include <fcntl.h>
#include <sys/mman.h>

/* ───────────── constants ───────────── */
#define SEQ_LEN   30
#define FPF       150    /* 63 lh_xyz + 63 rh_xyz + 12 lh_extra + 12 rh_extra */
#define NUM_CLS   57

/* hand_landmarks.cvimodel output layout (per hand, flat):
 *   [0..3]   : 4 rotated-bbox corner points (x0,y0,x1,y1,...) — 8 floats
 *   [8]      : score  (hand-presence confidence)
 *   [9]      : angle  (bbox rotation degrees)
 *   [10]     : class_id  (0=left, 1=right)
 *   [11..73] : 21 × (x, y, z) absolute image-space landmarks — 63 floats
 *
 * NOTE: confirm with model_tool --info if your firmware version differs.
 *       The offset LMKS_OFFSET below is what we skip to reach xyz data.
 */
#define LMKS_OFFSET  11   /* floats to skip before landmark xyz block */
#define LMKS_COUNT   63   /* 21 * 3 */
#define CLASS_OFFSET 10   /* float index of handedness (0=left,1=right) */

static const char *CN[NUM_CLS] = {
    "Hello","My","Name","Nice","Meet","You","Help",
    "GoodMorning","What","How","Fine","Eat","Burger",
    "Where","From","India","Indonesia","Yes","No","Bad",
    "0","1","2","3","4","5","6","7","8","9","10",
    "a","b","c","d","e","f","g","h","i","j","k","l","m",
    "n","o","p","q","r","s","t","u","v","w","x","y","z"
};

/* ───────────── globals ───────────── */
static volatile bool bExit = false;

/* sliding window buffer */
static float g_buf[SEQ_LEN][FPF];
static int   g_cnt = 0;

/* ASL Conv1D model handles */
static CVI_MODEL_HANDLE asl_model      = NULL;
static CVI_TENSOR      *asl_inputs     = NULL;
static CVI_TENSOR      *asl_outputs    = NULL;
static int32_t          asl_input_num  = 0;
static int32_t          asl_output_num = 0;

/* hand_landmarks model handles */
static CVI_MODEL_HANDLE lmk_model      = NULL;
static CVI_TENSOR      *lmk_inputs     = NULL;
static CVI_TENSOR      *lmk_outputs    = NULL;
static int32_t          lmk_input_num  = 0;
static int32_t          lmk_output_num = 0;

/* ───────────── normalise 21 xyz landmarks ───────────── */
/*
 * Subtract wrist (kp[0]) then divide by max 3-D distance.
 * Matches exactly what extract_keypoints() does in Colab.
 * Input:  raw[21][3]  (absolute pixel / normalised image coords)
 * Output: out[63]     (wrist-relative, scale-normalised, flattened)
 */
static void norm_xyz(float raw[21][3], float out[63])
{
    float wx = raw[0][0], wy = raw[0][1], wz = raw[0][2];
    float c[21][3];
    float md = 0.0f;

    for (int i = 0; i < 21; i++) {
        c[i][0] = raw[i][0] - wx;
        c[i][1] = raw[i][1] - wy;
        c[i][2] = raw[i][2] - wz;
        float d = sqrtf(c[i][0]*c[i][0] + c[i][1]*c[i][1] + c[i][2]*c[i][2]);
        if (d > md) md = d;
    }
    if (md > 1e-6f) {
        for (int i = 0; i < 21; i++) {
            c[i][0] /= md;
            c[i][1] /= md;
            c[i][2] /= md;
        }
    }
    for (int i = 0; i < 21; i++) {
        out[i*3+0] = c[i][0];
        out[i*3+1] = c[i][1];
        out[i*3+2] = c[i][2];
    }
}

/* ───────────── 12 extra features per hand (3-D version) ───────────── */
static void compute_extra(float xyz[63], float extra[12])
{
    float sum = 0.0f;
    for (int i = 0; i < 63; i++) sum += fabsf(xyz[i]);
    if (sum < 1e-6f) { memset(extra, 0, 12*sizeof(float)); return; }

    /* reinterpret as kp[21][3] */
    float (*kp)[3] = (float (*)[3])xyz;

    static const int pairs[10][2] = {
        {4,8},{4,12},{4,16},{4,20},
        {8,12},{8,16},{12,16},{16,20},
        {0,9},{0,12}
    };

    /* 10 × 3-D Euclidean distances */
    for (int p = 0; p < 10; p++) {
        int a = pairs[p][0], b = pairs[p][1];
        float dx = kp[a][0]-kp[b][0];
        float dy = kp[a][1]-kp[b][1];
        float dz = kp[a][2]-kp[b][2];
        extra[p] = sqrtf(dx*dx + dy*dy + dz*dz);
    }

    /* palm orientation: magnitude of cross product
     * v1 = wrist->index_MCP (kp[5]),  v2 = wrist->pinky_MCP (kp[17])
     * kp[0] is already at origin after norm */
    float v1x=kp[5][0], v1y=kp[5][1], v1z=kp[5][2];
    float v2x=kp[17][0],v2y=kp[17][1],v2z=kp[17][2];
    float cx = v1y*v2z - v1z*v2y;
    float cy = v1z*v2x - v1x*v2z;
    float cz = v1x*v2y - v1y*v2x;
    extra[10] = sqrtf(cx*cx + cy*cy + cz*cz);

    /* palm tilt: atan2 of wrist->middle_MCP in y,x */
    extra[11] = atan2f(kp[9][1], kp[9][0]);
}

/* ───────────── run hand_landmarks model on one bbox ───────────── */
/*
 * Maps NV21 frame via CVI_SYS_MmapCache, crops bbox region,
 * converts YUV→RGB, resizes to 224×224, writes floats into tensor,
 * runs forward pass, parses output.
 */
#define LMK_W 224
#define LMK_H 224
static int run_landmarks(VIDEO_FRAME_INFO_S *frame,
                         cvtdl_bbox_t *bbox,
                         float out_xyz[63],
                         int  *out_class)
{
    uint32_t fw = frame->stVFrame.u32Width;
    uint32_t fh = frame->stVFrame.u32Height;
    /* Clamp bbox */
    int x1 = (int)fmaxf(bbox->x1, 0);
    int y1 = (int)fmaxf(bbox->y1, 0);
    int x2 = (int)fminf(bbox->x2, (float)(fw - 1));
    int y2 = (int)fminf(bbox->y2, (float)(fh - 1));
    int bw = x2 - x1;
    int bh = y2 - y1;
    if (bw < 8 || bh < 8) return 0;

    /* Use virtual address directly — already mapped by the SDK */
    uint32_t y_stride  = frame->stVFrame.u32Stride[0];
    uint32_t uv_stride = frame->stVFrame.u32Stride[1];
    uint32_t y_size    = y_stride * fh;
    uint32_t uv_size   = uv_stride * (fh / 2);
    uint8_t *y_ptr  = (uint8_t *)CVI_SYS_Mmap(frame->stVFrame.u64PhyAddr[0], y_size);
    uint8_t *uv_ptr = (uint8_t *)CVI_SYS_Mmap(frame->stVFrame.u64PhyAddr[1], uv_size);
    if (!y_ptr || !uv_ptr) {
        printf("[WARN] CVI_SYS_Mmap failed\n");
        if (y_ptr)  CVI_SYS_Munmap(y_ptr, y_size);
        if (uv_ptr) CVI_SYS_Munmap(uv_ptr, uv_size);
        return 0;
    }
    uint8_t *in_ptr = (uint8_t *)CVI_NN_TensorPtr(&lmk_inputs[0]);
    if (!in_ptr) { CVI_SYS_Munmap(y_ptr, y_size); CVI_SYS_Munmap(uv_ptr, uv_size); return 0; }
    /* Get input tensor float pointer */

    float scale_x = (float)bw / (float)LMK_W;
    float scale_y = (float)bh / (float)LMK_H;

    for (int dy = 0; dy < LMK_H; dy++) {
        int src_y = y1 + (int)(dy * scale_y);
        if (src_y >= (int)fh) src_y = (int)fh - 1;
        for (int dx = 0; dx < LMK_W; dx++) {
            int src_x = x1 + (int)(dx * scale_x);
            if (src_x >= (int)fw) src_x = (int)fw - 1;
            uint8_t Y = y_ptr[src_y * y_stride + src_x];
            int uv_row = (src_y / 2) * uv_stride;
            int uv_col = (src_x / 2) * 2;
            uint8_t V  = uv_ptr[uv_row + uv_col];
            uint8_t U  = uv_ptr[uv_row + uv_col + 1];
            int Yv = (int)Y  - 16;
            int Uv = (int)U  - 128;
            int Vv = (int)V  - 128;
            int R = (298*Yv           + 409*Vv + 128) >> 8;
            int G = (298*Yv - 100*Uv - 208*Vv + 128) >> 8;
            int B = (298*Yv + 516*Uv           + 128) >> 8;
            R = R<0?0:(R>255?255:R);
            G = G<0?0:(G>255?255:G);
            B = B<0?0:(B>255?255:B);
            int idx = (dy * LMK_W + dx) * 3;
            in_ptr[idx+0] = (uint8_t)R;
            in_ptr[idx+1] = (uint8_t)G;
            in_ptr[idx+2] = (uint8_t)B;
        }
    }

    CVI_SYS_Munmap(y_ptr, y_size);
    CVI_SYS_Munmap(uv_ptr, uv_size);

    CVI_RC rc = CVI_NN_Forward(lmk_model, lmk_inputs, lmk_input_num,
                               lmk_outputs, lmk_output_num);
    if (rc != 0) { printf("[WARN] Landmark forward failed: %d\n", rc); return 0; }

    /* Output tensors:
     *   [0] = 1 float  : score (hand presence confidence)
     *   [1] = 1 float  : handedness (0=left, 1=right)
     *   [2] = 63 floats: 21*(x,y,z) landmarks
     */
    float *score_ptr = (float *)CVI_NN_TensorPtr(&lmk_outputs[0]);
    float *class_ptr = (float *)CVI_NN_TensorPtr(&lmk_outputs[1]);
    float *lmks_ptr  = (float *)CVI_NN_TensorPtr(&lmk_outputs[2]);
    if (!score_ptr || !class_ptr || !lmks_ptr) return 0;

    float score = score_ptr[0];
    /* score check disabled — detector already confirmed hand */

    *out_class = (int)(class_ptr[0] + 0.5f);

    float raw[21][3];
    for (int i = 0; i < 21; i++) {
        raw[i][0] = lmks_ptr[i*3 + 0];
        raw[i][1] = lmks_ptr[i*3 + 1];
        raw[i][2] = lmks_ptr[i*3 + 2];
    }
    norm_xyz(raw, out_xyz);
    return 1;
}

/* ───────────── build one 150-feature frame ───────────── */
static void build_frame(VIDEO_FRAME_INFO_S *frame,
                        cvtdl_object_t     *det,
                        float               feat[FPF])
{
    memset(feat, 0, FPF * sizeof(float));

    float lh_xyz[63] = {0};
    float rh_xyz[63] = {0};
    bool  got_left   = false;
    bool  got_right  = false;

    for (uint32_t i = 0; i < det->size && i < 2; i++) {
        float xyz[63];
        int   hand_class = 0;

        if (!run_landmarks(frame, &det->info[i].bbox, xyz, &hand_class))
            continue;

        /* hand_class: 0=left, 1=right (as reported by the model) */
        if (hand_class == 0 && !got_left) {
            memcpy(lh_xyz, xyz, 63*sizeof(float));
            got_left = true;
        } else if (hand_class == 1 && !got_right) {
            memcpy(rh_xyz, xyz, 63*sizeof(float));
            got_right = true;
        }
    }

    /* Layout: [lh_xyz(63) | rh_xyz(63) | lh_extra(12) | rh_extra(12)] */
    memcpy(&feat[0],   lh_xyz, 63*sizeof(float));
    memcpy(&feat[63],  rh_xyz, 63*sizeof(float));

    float lh_extra[12], rh_extra[12];
    compute_extra(lh_xyz, lh_extra);
    compute_extra(rh_xyz, rh_extra);

    memcpy(&feat[126], lh_extra, 12*sizeof(float));
    memcpy(&feat[138], rh_extra, 12*sizeof(float));
}

/* ───────────── run Conv1D classifier ───────────── */
static int run_asl_classify(void)
{
    if (g_cnt < SEQ_LEN) return -1;

    float *input_ptr = (float *)CVI_NN_TensorPtr(&asl_inputs[0]);
    if (!input_ptr) { printf("No ASL input ptr\n"); return -1; }
    memcpy(input_ptr, g_buf, SEQ_LEN * FPF * sizeof(float));

    CVI_RC rc = CVI_NN_Forward(asl_model, asl_inputs, asl_input_num,
                               asl_outputs, asl_output_num);
    if (rc != 0) { printf("ASL forward fail: %d\n", rc); return -1; }

    float *output_ptr = (float *)CVI_NN_TensorPtr(&asl_outputs[0]);
    if (!output_ptr) { printf("No ASL output ptr\n"); return -1; }

    int out_count = (int)CVI_NN_TensorCount(&asl_outputs[0]);
    int   best_idx = 0;
    float best_val = output_ptr[0];
    for (int i = 1; i < out_count && i < NUM_CLS; i++) {
        if (output_ptr[i] > best_val) {
            best_val = output_ptr[i];
            best_idx = i;
        }
    }
    if (best_idx < NUM_CLS)
        printf(">>> ASL: %s (%.1f%%)\n", CN[best_idx], best_val * 100.0f);

    return best_idx;
}

/* ───────────── signal handler ───────────── */
static void sig_h(CVI_S32 s) {
    signal(SIGINT,  SIG_IGN);
    signal(SIGTERM, SIG_IGN);
    if (s == SIGINT || s == SIGTERM) bExit = true;
}

/* ───────────── main inference thread ───────────── */
void *run_tdl(void *args)
{
    cvitdl_handle_t h = (cvitdl_handle_t)args;
    VIDEO_FRAME_INFO_S f;
    cvtdl_object_t det = {0};
    CVI_S32 r;
    int fc = 0;

    printf("Enter ASL-XYZ thread\n");
    while (!bExit) {
        r = CVI_VPSS_GetChnFrame(0, VPSS_CHN1, &f, 2000);
        if (r != CVI_SUCCESS) continue;

        memset(&det, 0, sizeof(det));
        r = CVI_TDL_Detection(h, &f,
                              CVI_TDL_SUPPORTED_MODEL_HAND_DETECTION, &det);
        if (r != CVI_TDL_SUCCESS) goto rel;

        if (det.size > 0) {
            float feat[FPF];
            build_frame(&f, &det, feat);

            /* sliding window */
            if (g_cnt >= SEQ_LEN) {
                memmove(g_buf[0], g_buf[1], (SEQ_LEN-1)*FPF*sizeof(float));
                memcpy(g_buf[SEQ_LEN-1], feat, FPF*sizeof(float));
            } else {
                memcpy(g_buf[g_cnt], feat, FPF*sizeof(float));
                g_cnt++;
            }
            fc++;

            if (g_cnt >= SEQ_LEN && fc % 10 == 0)
                run_asl_classify();
            else if (g_cnt < SEQ_LEN)
                printf("[F%d] hands=%d buf=%d/%d\n",
                       fc, det.size, g_cnt, SEQ_LEN);

            CVI_TDL_Free(&det);
        }

        rel: CVI_VPSS_ReleaseChnFrame(0, VPSS_CHN1, &f);
    }

    printf("Exit ASL-XYZ thread\n");
    pthread_exit(NULL);
}

/* ───────────── main ───────────── */
int main(int argc, char *argv[])
{
    if (argc != 4) {
        printf("Usage: %s DET_MODEL LANDMARKS_MODEL ASL_MODEL\n", argv[0]);
        printf("  DET_MODEL       : hand_detection_yolov8n_mv3_050_INT8_cv181x.cvimodel\n");
        printf("  LANDMARKS_MODEL : hand_landmarks.cvimodel  (or _bf16 variant)\n");
        printf("  ASL_MODEL       : asl_xyz_150_bf16.cvimodel\n");
        return -1;
    }

    signal(SIGINT,  sig_h);
    signal(SIGTERM, sig_h);

    /* ---- middleware init (unchanged from original) ---- */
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
    mc.stVBPoolConfig.astVBPoolSetup[0].enFormat    = VI_PIXEL_FORMAT;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32BlkCount = 5;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32Height   = ss.u32Height;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32Width    = ss.u32Width;
    mc.stVBPoolConfig.astVBPoolSetup[0].bBind       = true;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32VpssChnBinding  = VPSS_CHN0;
    mc.stVBPoolConfig.astVBPoolSetup[0].u32VpssGrpBinding  = 0;
    mc.stVBPoolConfig.astVBPoolSetup[1].enFormat    = VI_PIXEL_FORMAT;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32BlkCount = 5;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32Height   = vs.u32Height;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32Width    = vs.u32Width;
    mc.stVBPoolConfig.astVBPoolSetup[1].bBind       = true;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32VpssChnBinding  = VPSS_CHN1;
    mc.stVBPoolConfig.astVBPoolSetup[1].u32VpssGrpBinding  = 0;
    mc.stVBPoolConfig.astVBPoolSetup[2].enFormat    = PIXEL_FORMAT_BGR_888_PLANAR;
    mc.stVBPoolConfig.astVBPoolSetup[2].u32BlkCount = 3;
    mc.stVBPoolConfig.astVBPoolSetup[2].u32Height   = 720;
    mc.stVBPoolConfig.astVBPoolSetup[2].u32Width    = 1280;
    mc.stVBPoolConfig.astVBPoolSetup[2].bBind       = false;
    mc.stVPSSPoolConfig.u32VpssGrpCount = 1;
    mc.stVPSSPoolConfig.stVpssMode.aenInput[0] = VPSS_INPUT_MEM;
    mc.stVPSSPoolConfig.stVpssMode.enMode      = VPSS_MODE_DUAL;
    mc.stVPSSPoolConfig.stVpssMode.ViPipe[0]   = 0;
    mc.stVPSSPoolConfig.stVpssMode.aenInput[1] = VPSS_INPUT_ISP;
    mc.stVPSSPoolConfig.stVpssMode.ViPipe[1]   = 0;
    SAMPLE_TDL_VPSS_CONFIG_S *vc = &mc.stVPSSPoolConfig.astVpssConfig[0];
    vc->bBindVI = true;
    VPSS_GRP_DEFAULT_HELPER2(&vc->stVpssGrpAttr,
        ss.u32Width, ss.u32Height, VI_PIXEL_FORMAT, 1);
    vc->u32ChnCount  = 2;
    vc->u32ChnBindVI = 0;
    VPSS_CHN_DEFAULT_HELPER(&vc->astVpssChnAttr[0],
        vs.u32Width, vs.u32Height, VI_PIXEL_FORMAT, true);
    VPSS_CHN_DEFAULT_HELPER(&vc->astVpssChnAttr[1],
        vs.u32Width, vs.u32Height, VI_PIXEL_FORMAT, true);
    SAMPLE_TDL_Get_Input_Config(&mc.stVencConfig.stChnInputCfg);
    mc.stVencConfig.u32FrameWidth  = vs.u32Width;
    mc.stVencConfig.u32FrameHeight = vs.u32Height;
    SAMPLE_TDL_Get_RTSP_Config(&mc.stRTSPConfig.stRTSPConfig);

    SAMPLE_TDL_MW_CONTEXT ctx = {0};
    r = SAMPLE_TDL_Init_WM(&mc, &ctx);
    if (r != CVI_SUCCESS) { printf("MW fail %x\n", r); return -1; }

    cvitdl_handle_t th = NULL;
    GOTO_IF_FAILED(CVI_TDL_CreateHandle2(&th, 1, 0), r, f2);
    GOTO_IF_FAILED(CVI_TDL_SetVBPool(th, 0, 2), r, f1);
    CVI_TDL_SetVpssTimeout(th, 1000);

    /* ---- load hand detector (INT8, same as before) ---- */
    printf("Loading hand detector: %s\n", argv[1]);
    GOTO_IF_FAILED(CVI_TDL_OpenModel(th,
        CVI_TDL_SUPPORTED_MODEL_HAND_DETECTION, argv[1]), r, f1);

    /* ---- load hand_landmarks.cvimodel via raw CVI_NN API ---- */
    printf("Loading hand landmarks: %s\n", argv[2]);
    CVI_RC rc = CVI_NN_RegisterModel(argv[2], &lmk_model);
    if (rc != 0) {
        printf("Failed to load landmarks model: %d\n", rc); goto f1;
    }
    rc = CVI_NN_GetInputOutputTensors(lmk_model,
                                      &lmk_inputs,  &lmk_input_num,
                                      &lmk_outputs, &lmk_output_num);
    if (rc != 0) {
        printf("Failed to get landmark tensors: %d\n", rc);
        CVI_NN_CleanupModel(lmk_model); goto f1;
    }
    {
        CVI_SHAPE s = CVI_NN_TensorShape(&lmk_inputs[0]);
        printf("  Landmark input:  [%d,%d,%d,%d]\n",
               s.dim[0], s.dim[1], s.dim[2], s.dim[3]);
        printf("  Landmark outputs: %d tensors\n", lmk_output_num);
        for (int _i = 0; _i < lmk_output_num; _i++) {
            CVI_SHAPE os = CVI_NN_TensorShape(&lmk_outputs[_i]);
            printf("    [%d]: [%d,%d,%d,%d] (%d floats)\n", _i,
                   os.dim[0], os.dim[1], os.dim[2], os.dim[3],
                   (int)CVI_NN_TensorCount(&lmk_outputs[_i]));
        }
    }

    /* ---- load ASL Conv1D classifier ---- */
    printf("Loading ASL model: %s\n", argv[3]);
    rc = CVI_NN_RegisterModel(argv[3], &asl_model);
    if (rc != 0) {
        printf("Failed to load ASL model: %d\n", rc);
        CVI_NN_CleanupModel(lmk_model); goto f1;
    }
    rc = CVI_NN_GetInputOutputTensors(asl_model,
                                      &asl_inputs,  &asl_input_num,
                                      &asl_outputs, &asl_output_num);
    if (rc != 0) {
        printf("Failed to get ASL tensors: %d\n", rc);
        CVI_NN_CleanupModel(asl_model);
        CVI_NN_CleanupModel(lmk_model); goto f1;
    }
    {
        CVI_SHAPE s = CVI_NN_TensorShape(&asl_inputs[0]);
        printf("  ASL input:  [%d,%d,%d,%d]\n",
               s.dim[0], s.dim[1], s.dim[2], s.dim[3]);
        CVI_SHAPE os = CVI_NN_TensorShape(&asl_outputs[0]);
        printf("  ASL output: [%d,%d,%d,%d] (%d classes)\n",
               os.dim[0], os.dim[1], os.dim[2], os.dim[3],
               (int)CVI_NN_TensorCount(&asl_outputs[0]));
    }

    printf("\n=== ASL-XYZ Detection Started (%d classes) ===\n", NUM_CLS);
    printf("Features per frame: %d  (63 lh_xyz + 63 rh_xyz + 24 extra)\n", FPF);
    printf("Sequence length: %d frames\n\n", SEQ_LEN);

    memset(g_buf, 0, sizeof(g_buf));
    g_cnt = 0;

    pthread_t t;
    pthread_create(&t, NULL, run_tdl, th);
    pthread_join(t, NULL);

    CVI_NN_CleanupModel(asl_model);
    CVI_NN_CleanupModel(lmk_model);
    f1: CVI_TDL_DestroyHandle(th);
    f2: SAMPLE_TDL_Destroy_MW(&ctx);
    return 0;
}
