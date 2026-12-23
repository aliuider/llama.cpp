#include "common.cuh"
#include "fwht.cuh"

#include <cstdio>
#include <cstdlib>

template <int N>
__launch_bounds__(4*ggml_cuda_get_physical_warp_size(), 1)
__global__ void fwht_cuda(const float * src, float * dst, const int64_t n_rows, const float scale,
                         const half * __restrict__ sign, const int64_t sign_chunks) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const int64_t r = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;

    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;
    if (sign) {
        sign += (r % sign_chunks) * N;
    }

    static constexpr int el_w = N / warp_size;
    float     reg[el_w];
    const int lane = threadIdx.x;

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        const int j = i * warp_size + lane;
        // Same order as mul then fwht: (x * sign) * scale.
        reg[i] = (sign ? src[j] * __half2float(sign[j]) : src[j]) * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; j++) {
            const float val  = reg[j];
            const float val2 = __shfl_xor_sync(0xFFFFFFFF, val, h, warp_size);

            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];

                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }
}

// Direct-to-file launch log: the common logger is asynchronous and loses entries
// when the process aborts, so debug lines go to a file with a flush per line.
static void fwht_debug_log(const int n, const int64_t rows, const dim3 grid, const dim3 block,
                           const void * src, const void * dst, const void * sign, const int64_t sign_chunks) {
    if (getenv("GGML_CUDA_PULI_FUSE_DEBUG") == nullptr) {
        return;
    }
    FILE * f = fopen("puli-fusion-debug.log", "a");
    if (f == nullptr) {
        return;
    }
    fprintf(f, "fwht n=%d rows=%lld grid=(%u,%u,%u) block=(%u,%u,%u) src=%p dst=%p sign=%p chunks=%lld\n",
            n, (long long) rows, grid.x, grid.y, grid.z, block.x, block.y, block.z,
            src, dst, sign, (long long) sign_chunks);
    fclose(f);
}

// n_chunk is the transform length; the input is viewed as (n_elems / n_chunk) rows of n_chunk.
static bool ggml_cuda_op_fwht_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                                  const half * sign, int64_t sign_chunks, int64_t n_chunk, ggml_tensor * dst) {
    GGML_ASSERT(ggml_nelements(src) == ggml_nelements(dst));
    GGML_ASSERT(n_chunk > 0 && ggml_nelements(src) % n_chunk == 0);
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int     n    = (int) n_chunk;
    const int64_t rows = ggml_nelements(src) / n_chunk;

    // Nothing to transform: a zero-row launch has grid 0 and fails with "invalid argument".
    if (rows <= 0) {
        return true;
    }

    const float * src_d = (const float *) src->data;
    float *       dst_d = (float *) dst->data;

    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int rows_per_block = 4;

    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;

    cudaStream_t                         stream = ctx.stream();
    dim3                                 grid_dims(num_blocks, 1, 1);
    dim3                                 block_dims(warp_size, rows_per_block, 1);
    const ggml_cuda_kernel_launch_params launch_params =
        ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);

    const float scale = 1 / sqrtf((float) n);

    fwht_debug_log(n, rows, grid_dims, block_dims, src_d, dst_d, sign, sign_chunks);

    switch (n) {
        case 64:
            ggml_cuda_kernel_launch(fwht_cuda<64>, launch_params, src_d, dst_d, rows, scale, sign, sign_chunks);
            return true;
        case 128:
            ggml_cuda_kernel_launch(fwht_cuda<128>, launch_params, src_d, dst_d, rows, scale, sign, sign_chunks);
            return true;
        case 256:
            ggml_cuda_kernel_launch(fwht_cuda<256>, launch_params, src_d, dst_d, rows, scale, sign, sign_chunks);
            return true;
        case 512:
            ggml_cuda_kernel_launch(fwht_cuda<512>, launch_params, src_d, dst_d, rows, scale, sign, sign_chunks);
            return true;
        default:
            return false;
    }
}

bool ggml_cuda_op_fwht(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    return ggml_cuda_op_fwht_impl(ctx, src, nullptr, 1, src->ne[0], dst);
}

bool ggml_cuda_op_fwht_signed(ggml_backend_cuda_context & ctx, const ggml_tensor * src,
                             const ggml_tensor * sign, int64_t sign_chunks, ggml_tensor * dst) {
    GGML_ASSERT(sign->type == GGML_TYPE_F16);
    GGML_ASSERT(sign->ne[0] == sign_chunks * 512);
    GGML_ASSERT(src->ne[0] == sign->ne[0]);
    return ggml_cuda_op_fwht_impl(ctx, src, (const half *) sign->data, sign_chunks, 512, dst);
}
