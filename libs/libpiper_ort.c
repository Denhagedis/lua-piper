#include <onnxruntime_c_api.h>
#include <stdlib.h>

static const OrtApi* g_ort = NULL;
static OrtEnv* g_env = NULL;
static OrtMemoryInfo* g_mem = NULL;

int piper_init() {
    g_ort = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!g_ort) return -1;
    g_ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "piper", &g_env);
    g_ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &g_mem);
    return 0;
}

OrtSession* piper_load_model(const char* model_path) {
    OrtSessionOptions* opts;
    OrtSession* session;
    g_ort->CreateSessionOptions(&opts);
    g_ort->CreateSession(g_env, model_path, opts, &session);
    g_ort->ReleaseSessionOptions(opts);
    return session;
}

// Runs inference and writes audio length to *out_samples. Caller must free returned float*.
float* piper_infer(OrtSession* session, const int64_t* phoneme_ids, int64_t num_ids,
                   float noise_scale, float length_scale, float noise_w, int64_t* out_samples) {
    int64_t input_shape[2] = {1, num_ids};
    int64_t lengths_shape[1] = {1};
    int64_t scales_shape[1] = {3};
    float scales[3] = {noise_scale, length_scale, noise_w};

    OrtValue *in_tensor = NULL, *len_tensor = NULL, *scale_tensor = NULL, *out_tensor = NULL;
    g_ort->CreateTensorWithDataAsOrtValue(g_mem, (void*)phoneme_ids, num_ids * sizeof(int64_t), input_shape, 2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in_tensor);
    g_ort->CreateTensorWithDataAsOrtValue(g_mem, &num_ids, sizeof(int64_t), lengths_shape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &len_tensor);
    g_ort->CreateTensorWithDataAsOrtValue(g_mem, scales, 3 * sizeof(float), scales_shape, 1, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &scale_tensor);

    const char* input_names[] = {"input", "input_lengths", "scales"};
    const OrtValue* inputs[] = {in_tensor, len_tensor, scale_tensor};
    const char* output_names[] = {"output"};

    g_ort->Run(session, NULL, input_names, inputs, 3, output_names, 1, &out_tensor);

    OrtTensorTypeAndShapeInfo* shape_info;
    g_ort->GetTensorTypeAndShape(out_tensor, &shape_info);
    size_t elem_count = 0;
    g_ort->GetTensorShapeElementCount(shape_info, &elem_count);
    *out_samples = (int64_t)elem_count;

    g_ort->ReleaseTensorTypeAndShapeInfo(shape_info);

    float* raw_audio = NULL;
    g_ort->GetTensorMutableData(out_tensor, (void**)&raw_audio);

    float* audio_copy = (float*)malloc((*out_samples) * sizeof(float));
    for (int64_t i = 0; i < *out_samples; i++) audio_copy[i] = raw_audio[i];

    g_ort->ReleaseValue(in_tensor);
    g_ort->ReleaseValue(len_tensor);
    g_ort->ReleaseValue(scale_tensor);
    g_ort->ReleaseValue(out_tensor);
    return audio_copy;
                   }

void piper_free_audio(float* ptr) { free(ptr); }

                   void piper_free_model(OrtSession* session) {
    if (session && g_ort) g_ort->ReleaseSession(session);
}

