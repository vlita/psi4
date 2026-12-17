#ifdef USING_cuEST

#include "mp2_kernels.h"

#include <stdexcept>
#include <vector>

// this kernel is adapted from the CUDALibrarySamples mp2 code
__global__
void make_pair_amplitudes_ij(
    long long i,
    long long j,
    long long nvir,
    const double* iajb,
    const double* eps_occ,
    const double* eps_vir,
    double* iajb_d
) {
    // for maximum memory coalescing, idx x handles b and idx y handles a
    long long rel_a = (long long) blockIdx.y * blockDim.y + threadIdx.y;
    long long rel_b = (long long) blockIdx.x * blockDim.x + threadIdx.x;

    if (rel_a < nvir && rel_b < nvir) {
        double denominator = eps_occ[i] + eps_occ[j] - eps_vir[rel_a] - eps_vir[rel_b];
        double numerator = iajb[rel_a * nvir + rel_b];
        iajb_d[rel_a * nvir + rel_b] = numerator * (fabs(denominator) < 1e-20 ? 1e20 : 1.0 / denominator);
    }
}

void pair_amplitudes_ij(
    int i,
    int j,
    int nvir,
    const double* iajb,
    const double* eps_occ,
    const double* eps_vir,
    double* iajb_d,
    cudaStream_t stream
) {
    // schedule thread blocks of 256 elements each (16x16)
    dim3 DimGrid((nvir + 16 - 1) / 16, (nvir + 16 - 1) / 16, 1);
    dim3 DimBlock(16, 16, 1);
    make_pair_amplitudes_ij<<<DimGrid, DimBlock, 0, stream>>>(i, j, nvir, iajb, eps_occ, eps_vir, iajb_d);
}

// for maximum memory coalescing in the kernels below, idx x runs along a row (columns) and idx y runs down the rows

// block_amplitudes runs a fixed grid of this many 256-thread blocks over the elements (a grid-stride loop), so the
// per-block energy partial sums fit in a small buffer that is summed on the host
constexpr int amplitude_threads = 256;
constexpr int amplitude_blocks = 1024;

__global__
void make_block_amplitudes(
    long long nx1,
    long long ny1,
    long long nx2,
    long long ny2,
    bool swap_outer,
    const double* eps_x1,
    const double* eps_y1,
    const double* eps_x2,
    const double* eps_y2,
    double* I,
    double* T,
    double* partials
) {
    long long ld = nx2 * ny2;
    long long n = nx1 * ny1 * ld;

    double e_ss = 0.0;
    double e_os = 0.0;

    for (long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (long long) gridDim.x * blockDim.x) {
        long long row = idx / ld;
        long long col = idx % ld;
        long long x1 = row / ny1;
        long long y1 = row % ny1;
        long long x2 = col / ny2;
        long long y2 = col % ny2;

        // each unordered pair {element, exchange partner} is handled by the thread of its lower-triangle member
        long long partner;
        if (swap_outer) {
            if (x2 > x1) continue;
            partner = (x2 * ny1 + y1) * ld + x1 * ny2 + y2;
        } else {
            if (y2 > y1) continue;
            partner = (x1 * ny1 + y2) * ld + x2 * ny2 + y1;
        }

        // the denominator is symmetric under the swap, so the pair shares it
        double inv_D = 1.0 / (eps_x1[x1] + eps_x2[x2] - eps_y1[y1] - eps_y2[y2]);
        double iajb = I[idx];
        double ibja = I[partner];

        T[idx] = (2.0 * iajb - ibja) * inv_D;
        I[idx] = iajb * inv_D;
        e_ss += (iajb * iajb - iajb * ibja) * inv_D;
        e_os += iajb * iajb * inv_D;

        if (partner != idx) {
            T[partner] = (2.0 * ibja - iajb) * inv_D;
            I[partner] = ibja * inv_D;
            e_ss += (ibja * ibja - ibja * iajb) * inv_D;
            e_os += ibja * ibja * inv_D;
        }
    }

    if (partials == nullptr) return;

    // reduce the thread sums within the block; one (e_ss, e_os) pair per block goes out
    __shared__ double s_ss[amplitude_threads];
    __shared__ double s_os[amplitude_threads];
    s_ss[threadIdx.x] = e_ss;
    s_os[threadIdx.x] = e_os;
    __syncthreads();
    for (int stride = amplitude_threads / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_ss[threadIdx.x] += s_ss[threadIdx.x + stride];
            s_os[threadIdx.x] += s_os[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[2 * blockIdx.x] = s_ss[0];
        partials[2 * blockIdx.x + 1] = s_os[0];
    }
}

void block_amplitudes(
    int nx1,
    int ny1,
    int nx2,
    int ny2,
    bool swap_outer,
    const double* eps_x1,
    const double* eps_y1,
    const double* eps_x2,
    const double* eps_y2,
    double* I,
    double* T,
    double* e_ss,
    double* e_os,
    cudaStream_t stream
) {
    if (swap_outer ? (nx1 != nx2) : (ny1 != ny2)) {
        throw std::runtime_error("block_amplitudes: the swapped index pair must have equal extents.");
    }

    bool energies = (e_ss != nullptr && e_os != nullptr);
    double* partials = nullptr;
    if (energies) {
        if (cudaMalloc((void**) &partials, sizeof(double) * 2 * amplitude_blocks) != cudaSuccess) {
            throw std::runtime_error("block_amplitudes: cudaMalloc failed.");
        }
    }

    make_block_amplitudes<<<amplitude_blocks, amplitude_threads, 0, stream>>>(
        nx1, ny1, nx2, ny2, swap_outer, eps_x1, eps_y1, eps_x2, eps_y2, I, T, partials);

    if (energies) {
        std::vector<double> h_partials(2 * amplitude_blocks);
        cudaMemcpyAsync(h_partials.data(), partials, sizeof(double) * 2 * amplitude_blocks, cudaMemcpyDeviceToHost,
                        stream);
        cudaStreamSynchronize(stream);
        for (int b = 0; b < amplitude_blocks; b++) {
            *e_ss += h_partials[2 * b];
            *e_os += h_partials[2 * b + 1];
        }
        cudaFree(partials);
    }
}

__global__
void make_apply_denominator(
    long long nvir,
    long long nocc,
    bool invert,
    double alpha,
    double beta,
    const double* eps_occ,
    const double* eps_vir,
    const double* x,
    double* y
) {
    long long a = (long long) blockIdx.y * blockDim.y + threadIdx.y;
    long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;

    if (a < nvir && i < nocc) {
        long long idx = a * nocc + i;
        double denominator = eps_vir[a] - eps_occ[i];
        double weight = invert ? 1.0 / denominator : denominator;
        y[idx] = beta * y[idx] + alpha * x[idx] * weight;
    }
}

void apply_denominator(
    int nvir,
    int nocc,
    bool invert,
    double alpha,
    double beta,
    const double* eps_occ,
    const double* eps_vir,
    const double* x,
    double* y,
    cudaStream_t stream
) {
    dim3 DimGrid((nocc + 16 - 1) / 16, (nvir + 16 - 1) / 16, 1);
    dim3 DimBlock(16, 16, 1);
    make_apply_denominator<<<DimGrid, DimBlock, 0, stream>>>(nvir, nocc, invert, alpha, beta, eps_occ, eps_vir, x, y);
}

__global__
void make_scale_rows(
    long long nrows,
    long long ncols,
    const double* scales,
    double* matrix
) {
    long long row = (long long) blockIdx.y * blockDim.y + threadIdx.y;
    long long col = (long long) blockIdx.x * blockDim.x + threadIdx.x;

    if (row < nrows && col < ncols) {
        matrix[row * ncols + col] *= scales[row];
    }
}

void scale_rows(
    int nrows,
    int ncols,
    const double* scales,
    double* matrix,
    cudaStream_t stream
) {
    dim3 DimGrid((ncols + 16 - 1) / 16, (nrows + 16 - 1) / 16, 1);
    dim3 DimBlock(16, 16, 1);
    make_scale_rows<<<DimGrid, DimBlock, 0, stream>>>(nrows, ncols, scales, matrix);
}

__global__
void make_scatter_block(
    long long nrows,
    long long ncols,
    long long ld_dst,
    double alpha,
    const double* src,
    double* dst
) {
    long long row = (long long) blockIdx.y * blockDim.y + threadIdx.y;
    long long col = (long long) blockIdx.x * blockDim.x + threadIdx.x;

    if (row < nrows && col < ncols) {
        dst[row * ld_dst + col] = alpha * src[row * ncols + col];
    }
}

void scatter_block(
    int nrows,
    int ncols,
    int ld_dst,
    double alpha,
    const double* src,
    double* dst,
    cudaStream_t stream
) {
    dim3 DimGrid((ncols + 16 - 1) / 16, (nrows + 16 - 1) / 16, 1);
    dim3 DimBlock(16, 16, 1);
    make_scatter_block<<<DimGrid, DimBlock, 0, stream>>>(nrows, ncols, ld_dst, alpha, src, dst);
}

__global__
void make_set_diagonal(
    long long count,
    long long ld,
    double value,
    double* matrix
) {
    long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < count) {
        matrix[idx * ld + idx] = value;
    }
}

void set_diagonal(
    int count,
    int ld,
    double value,
    double* matrix,
    cudaStream_t stream
) {
    make_set_diagonal<<<(count + 256 - 1) / 256, 256, 0, stream>>>(count, ld, value, matrix);
}

__global__
void make_energy_weighted_P(
    long long nmo,
    long long nocc,
    const double* eps,
    const double* P,
    double* W
) {
    long long p = (long long) blockIdx.y * blockDim.y + threadIdx.y;
    long long q = (long long) blockIdx.x * blockDim.x + threadIdx.x;

    if (p < nmo && q < nmo) {
        double weight;
        if (p >= nocc && q < nocc) {
            weight = eps[q];
        } else if (p < nocc && q >= nocc) {
            weight = eps[p];
        } else {
            weight = 0.5 * (eps[p] + eps[q]);
        }
        W[p * nmo + q] = weight * P[p * nmo + q];
    }
}

void make_W(
    int nmo,
    int nocc,
    const double* eps,
    const double* P,
    double* W,
    cudaStream_t stream
) {
    dim3 DimGrid((nmo + 16 - 1) / 16, (nmo + 16 - 1) / 16, 1);
    dim3 DimBlock(16, 16, 1);
    make_energy_weighted_P<<<DimGrid, DimBlock, 0, stream>>>(nmo, nocc, eps, P, W);
}

__global__
void make_transpose_blocks(
    long long nblocks,
    long long nrows,
    long long ncols,
    const double* in,
    double* out
) {
    long long row = (long long) blockIdx.y * blockDim.y + threadIdx.y;
    long long col = (long long) blockIdx.x * blockDim.x + threadIdx.x;

    // gridDim.z is capped at 65535, so the blocks are strided over
    for (long long block = blockIdx.z; block < nblocks; block += gridDim.z) {
        if (row < nrows && col < ncols) {
            out[block * nrows * ncols + col * nrows + row] =
                in[block * nrows * ncols + row * ncols + col];
        }
    }
}

void transpose_blocks(
    size_t nblocks,
    int nrows,
    int ncols,
    const double* in,
    double* out,
    cudaStream_t stream
) {
    unsigned int zblocks = (unsigned int) (nblocks < 65535 ? nblocks : 65535);
    dim3 DimGrid((ncols + 16 - 1) / 16, (nrows + 16 - 1) / 16, zblocks);
    dim3 DimBlock(16, 16, 1);
    make_transpose_blocks<<<DimGrid, DimBlock, 0, stream>>>(nblocks, nrows, ncols, in, out);
}

#endif // USING_cuEST