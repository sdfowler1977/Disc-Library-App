#ifndef DISC_SIGNAL_H
#define DISC_SIGNAL_H
#include <stdint.h>

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t scale;
    uint32_t reserved;
} DiscSignalRequest;

/* Matches FastRPC remote_arg.buf on a 32-bit DSP target. */
typedef struct {
    void *data;
    int32_t bytes;
} DiscSignalBuffer;
typedef union {
    DiscSignalBuffer buf;
    uint64_t handle;
} DiscSignalArg;

int disc_signal_process(const DiscSignalRequest *request,
                        const uint16_t *input, uint16_t *output);
int disc_signal_convolve(const DiscSignalRequest *request,
                         const float *input, const float *weights, float *output);
int disc_signal_skel_open(const char *name, uint64_t *handle);
int disc_signal_skel_invoke(uint64_t handle, uint32_t scalars,
                            DiscSignalArg *args);
int disc_signal_skel_handle_invoke(uint64_t handle, uint32_t scalars,
                                   DiscSignalArg *args);
int disc_signal_skel_close(uint64_t handle);
#endif
