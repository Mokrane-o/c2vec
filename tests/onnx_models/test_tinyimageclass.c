
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

// Helper macros for dynamic entry-point names
#define CONCAT_IMPL(a, b) a##b
#define CONCAT(a, b) CONCAT_IMPL(a, b)

#define STRINGIFY_IMPL(value) #value
#define STRINGIFY(value) STRINGIFY_IMPL(value)
#define MODEL_NAME_STR STRINGIFY(MODEL_NAME)

#define SCALAR_ENTRY CONCAT(MODEL_NAME, _scalar_entry)
#define RVV_ENTRY    CONCAT(MODEL_NAME, _rvv_entry)

// Entry points renamed by diagnosis.sh
extern void SCALAR_ENTRY(const float input[1][32][32][3],
                         float output[1][10]);

extern void RVV_ENTRY(const float input[1][32][32][3],
                      float output[1][10]);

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

        if (length == 0 || length >= sizeof classes[count])
            continue;

        memcpy(classes[count], name, length);
        classes[count][length] = '\0';
        ++count;
    }

    fclose(file);
    return count;
}

static void report(const char *model,
                   const float output[1][10],
                   char classes[10][64]) {
    int best = 0;

    printf("%s probabilities:\n", model);

    for (int i = 0; i < 10; ++i)
        printf("  %-10s %.6f\n", classes[i], output[0][i]);

    for (int i = 1; i < 10; ++i)
        if (output[0][i] > output[0][best])
            best = i;

    printf("%s: %s (class %d, confidence %.6f)\n",
           model, classes[best], best + 1, output[0][best]);
}

int main(int argc, char **argv) {
    const char *csv = argc > 1 ? argv[1] : "cifar10_classes.csv";
    char classes[10][64] = {{0}};

    // TinyImageClass uses NHWC input layout
    float input[1][32][32][3] = {{{{0}}}};

    float scalar_output[1][10] = {{0}};
    float rvv_output[1][10] = {{0}};

    int count = load_classes(csv, classes);

    if (count != 10) {
        fprintf(stderr,
                "Expected 10 class names in %s, found %d\n",
                csv, count);
        return 1;
    }

    printf("========================================\n");
    printf("Running Comparison for: %s\n", MODEL_NAME_STR);
    printf("Input Shape: [1, 32, 32, 3] (NHWC)\n");
    printf("========================================\n");

    // Execute scalar and RVV implementations
    SCALAR_ENTRY(input, scalar_output);
    RVV_ENTRY(input, rvv_output);

    report("C (Scalar)", scalar_output, classes);
    printf("\n");
    report("RVV (Vector)", rvv_output, classes);

    // Numerical verification
    float max_diff = 0.0f;

    for (int i = 0; i < 10; ++i) {
        float diff = fabsf(scalar_output[0][i] -
                           rvv_output[0][i]);

        if (diff > max_diff)
            max_diff = diff;
    }

    printf("----------------------------------------\n");
    printf("Max absolute difference (Scalar vs RVV): %.6f\n",
           max_diff);
    printf("========================================\n");

    return 0;
}
