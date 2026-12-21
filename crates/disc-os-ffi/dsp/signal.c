#include "signal.h"

/* Optional device queue ABI, resolved by the DSP loader when supported. */
extern int dspqueue_import(uint64_t, void *, void *, void *, void **) __attribute__((weak));
extern int dspqueue_read(void *, uint32_t *, uint32_t, uint32_t *, void *,
                         uint32_t, uint32_t *, uint8_t *, uint32_t) __attribute__((weak));
extern int dspqueue_write(void *, uint32_t, uint32_t, void *, uint32_t,
                          const uint8_t *, uint32_t) __attribute__((weak));
extern int dspqueue_close(void *) __attribute__((weak));

static int run_request(const DiscSignalRequest *request,
                       const DiscSignalArg *input, DiscSignalArg *output) {
    if (!request || !input || !output) return -1;
    if (request->scale != 1 && request->scale != 2) return -1;
    uint64_t pixels = (uint64_t)request->width * request->height;
    uint64_t output_pixels = pixels * request->scale * request->scale;
    if (!pixels || pixels > 0x3fffffffu ||
        output_pixels > 0x3fffffffu || !input->buf.data || !output->buf.data ||
        input->buf.bytes != (int32_t)(pixels * 2) ||
        output->buf.bytes != (int32_t)(output_pixels * 2)) return -1;
    return disc_signal_process(request, (const uint16_t *)input->buf.data,
                               (uint16_t *)output->buf.data);
}

static int run_convolve(const DiscSignalArg *args) {
    if (!args || !args[0].buf.data || !args[1].buf.data ||
        !args[2].buf.data || !args[3].buf.data ||
        args[0].buf.bytes != (int32_t)sizeof(DiscSignalRequest)) return -1;
    const DiscSignalRequest *r = (const DiscSignalRequest *)args[0].buf.data;
    uint64_t pixels = (uint64_t)r->width * r->height;
    if (!pixels || !r->scale || !r->reserved ||
        pixels > 0x1fffffffu ||
        r->scale > 0x1fffffffu / pixels ||
        r->reserved > 0x1fffffffu / pixels ||
        r->scale > 0x1fffffffu / 9u ||
        r->reserved > 0x1fffffffu / ((uint64_t)r->scale * 9u)) return -1;
    uint64_t input = pixels * r->scale;
    uint64_t output = pixels * r->reserved;
    uint64_t weights = (uint64_t)r->scale * r->reserved * 9u;
    if (
        input > 0x1fffffffu || output > 0x1fffffffu ||
        weights > 0x1fffffffu ||
        args[1].buf.bytes != (int32_t)(input * 4u) ||
        args[2].buf.bytes != (int32_t)(weights * 4u) ||
        args[3].buf.bytes != (int32_t)(output * 4u)) return -1;
    return disc_signal_convolve(r, (const float *)args[1].buf.data,
                                (const float *)args[2].buf.data,
                                (float *)args[3].buf.data);
}

int disc_signal_skel_open(const char *name, uint64_t *handle) {
    if (!name || !handle) return -1;
    *handle = 1;
    return 0;
}

int disc_signal_skel_close(uint64_t handle) { return handle == 1 ? 0 : -1; }

int disc_signal_skel_invoke(uint64_t handle, uint32_t scalars,
                            DiscSignalArg *args) {
    if (handle != 1 || scalars != 0x02020100u || !args ||
        args[0].buf.bytes != (int32_t)sizeof(DiscSignalRequest) || !args[0].buf.data) return -1;
    return run_request((const DiscSignalRequest *)args[0].buf.data, &args[1], &args[2]);
}

static int run_queue(DiscSignalArg *args) {
    if (!dspqueue_import || !dspqueue_read || !dspqueue_write || !dspqueue_close ||
        !args[0].buf.data || args[0].buf.bytes != 8) return -1;
    const uint8_t *id_bytes = (const uint8_t *)args[0].buf.data;
    uint64_t queue_id = 0;
    for (unsigned i = 0; i < 8; ++i) queue_id |= (uint64_t)id_bytes[i] << (8u * i);
    void *queue = 0;
    int status = dspqueue_import(queue_id, 0, 0, 0, &queue);
    if (status || !queue) return status ? status : -1;
    DiscSignalRequest request = {0};
    uint32_t flags = 0, buffers = 0, bytes = 0;
    status = dspqueue_read(queue, &flags, 0, &buffers, 0, sizeof(request),
                           &bytes, (uint8_t *)&request, 1000000u);
    if (!status && (flags & 1u) && !buffers && bytes == sizeof(request))
        status = run_request(&request, &args[1], &args[2]);
    else if (!status) status = -1;
    int32_t completion = status;
    int written = dspqueue_write(queue, 1, 0, 0, sizeof(completion),
                                 (const uint8_t *)&completion, 1000000u);
    int closed = dspqueue_close(queue);
    if (!status && written) status = written;
    if (!status && closed) status = closed;
    return status;
}

__attribute__((visibility("default")))
int disc_signal_skel_handle_invoke(uint64_t handle, uint32_t scalars,
                                   DiscSignalArg *args) {
    if (!args) return -1;
    if (handle == 0 && scalars == 0x00020001u) {
        if (args[0].buf.bytes != 4 || !args[0].buf.data ||
            args[1].buf.bytes <= 0 || !args[1].buf.data ||
            *(const int32_t *)args[0].buf.data != args[1].buf.bytes ||
            ((const char *)args[1].buf.data)[args[1].buf.bytes - 1] != 0) return -1;
        return disc_signal_skel_open((const char *)args[1].buf.data, &args[2].handle);
    }
    if (handle == 0 && scalars == 0x01000010u)
        return disc_signal_skel_close(args[0].handle);
    if (handle == 1 && scalars == 0x03020100u) return run_queue(args);
    if (handle == 1 && scalars == 0x04030100u) return run_convolve(args);
    return disc_signal_skel_invoke(handle, scalars, args);
}
