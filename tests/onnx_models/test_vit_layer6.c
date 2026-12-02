#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// Helper macros to paste tokens dynamically (e.g., vit_layer6 + _scalar_entry)
#define CONCAT_IMPL(a, b) a##b
#define CONCAT(a, b) CONCAT_IMPL(a, b)

#define STRINGIFY_IMPL(value) #value
#define STRINGIFY(value) STRINGIFY_IMPL(value)
#define MODEL_NAME_STR STRINGIFY(MODEL_NAME)

#define SCALAR_ENTRY CONCAT(MODEL_NAME, _scalar_entry)

#ifndef RVV_ENTRY
#define RVV_ENTRY CONCAT(MODEL_NAME, _rvv_entry)
#endif

#ifndef SVE_ENTRY
#define SVE_ENTRY CONCAT(MODEL_NAME, _sve_entry)
#endif

#if defined(USE_RVV) || defined(RVV_BACKEND)
#ifndef VEC_ENTRY
#define VEC_ENTRY RVV_ENTRY
#endif
#ifndef VEC_LABEL
#define VEC_LABEL "RVV (Vector)"
#endif
#ifndef VEC_SHORT_NAME
#define VEC_SHORT_NAME "RVV"
#endif
#else
#ifndef VEC_ENTRY
#define VEC_ENTRY SVE_ENTRY
#endif
#ifndef VEC_LABEL
#define VEC_LABEL "SVE (Vector)"
#endif
#ifndef VEC_SHORT_NAME
#define VEC_SHORT_NAME "SVE"
#endif
#endif

// Forward declare using flexible signatures to prevent compiler type mismatches
// across different model shapes (ViT vs YOLO vs ResNet)
extern void SCALAR_ENTRY();
extern void VEC_ENTRY();

static int load_classes(const char *path, char classes[10][64]) {
    FILE *file = fopen(path, "r");
    char line[256];
    int count = 0;
    if (!file) {
        perror(path);
        return -1;
    }
    while (count < 10 && fgets(line, sizeof line, file)) {
        char *comma = strchr(line, ',');
        char *name;
        size_t length;
        if (!comma) continue;
        name = comma + 1;
        while (*name == ' ' || *name == '\t') ++name;
        length = strcspn(name, ",\r\n\t ");
        if (length == 0 || length >= sizeof classes[count]) continue;
        memcpy(classes[count], name, length);
        classes[count][length] = '\0';
        ++count;
    }
    fclose(file);
    return count;
}

static void report(const char *model, const float output[1][10], char classes[10][64]) {
    int best = 0;
    printf("%s probabilities:\n", model);
    for (int i = 0; i < 10; ++i)
        printf("  %-10s %.6f\n", classes[i], output[0][i]);
    for (int i = 1; i < 10; ++i)
        if (output[0][i] > output[0][best]) best = i;
    printf("%s: %s (class %d, confidence %.6f)\n",
           model, classes[best], best + 1, output[0][best]);
}

int main(int argc, char **argv) {
    const char *csv = argc > 1 ? argv[1] : "cifar10_classes.csv";
    char classes[10][64] = {{0}};

    // Note: If you want this template to handle non-CIFAR models like YOLO,
    // input/output buffer initializations can be handled dynamically or conditionally.
    float input[1][3][32][32] = {{{{0}}}};
    float scalar_output[1][10], vec_output[1][10];

    int count = load_classes(csv, classes);
    if (count != 10) {
        fprintf(stderr, "Expected 10 class names in %s, found %d\n", csv, count);
        return 1;
    }

    printf("========================================\n");
    printf("Running Comparison for: %s (%s)\n", MODEL_NAME_STR, VEC_SHORT_NAME);
    printf("========================================\n");

    // Call the dynamically resolved entries linked from scalar.o and vector object
    // (Cast to match expected pointer signature if your models share a uniform type)
    ((void (*)(const float(*)[3][32][32], float(*)[10]))SCALAR_ENTRY)(input, scalar_output);
    ((void (*)(const float(*)[3][32][32], float(*)[10]))VEC_ENTRY)(input, vec_output);

    report("C (Scalar)", scalar_output, classes);
    printf("\n");
    report(VEC_LABEL, vec_output, classes);

    // Optional numerical verification
    float max_diff = 0.0f;
    for (int i = 0; i < 10; ++i) {
        float diff = fabsf(scalar_output[0][i] - vec_output[0][i]);
        if (diff > max_diff) max_diff = diff;
    }
    printf("----------------------------------------\n");
    printf("Max absolute difference (Scalar vs %s): %.6f\n", VEC_SHORT_NAME, max_diff);
    printf("========================================\n");

    return 0;
}