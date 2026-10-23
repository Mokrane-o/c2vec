#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void tinyimageclass_scalar_entry(const float input[1][32][32][3], float output[1][10]);
void tinyimageclass_rvv_entry(const float input[1][32][32][3], float output[1][10]);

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
    float input[1][32][32][3] = {{{{0}}}};
    float scalar_output[1][10], rvv_output[1][10];
    int count = load_classes(csv, classes);
    if (count != 10) {
        fprintf(stderr, "Expected 10 class names in %s, found %d\n", csv, count);
        return 1;
    }
    tinyimageclass_scalar_entry(input, scalar_output);
    tinyimageclass_rvv_entry(input, rvv_output);
    puts("TinyImageClass on a zero-filled 32x32 RGB input:");
    report("C", scalar_output, classes);
    report("RVV", rvv_output, classes);
    return 0;
}
