#pragma once
#ifdef USING_cuEST

#include <cuda_runtime.h>

// GPU kernel to update iajb with energy denominator eps[i] + eps[j] - eps[a] - eps[b] for fixed i,j
void pair_amplitudes_ij(int i, int j, int nvir, const double* iajb, const double* eps_occ, const double* eps_vir, double* iajb_d, cudaStream_t stream);

// The kernels below are adapted from the CUDALibrarySamples mp2-grad-1 example; all matrices are row-major

// Amplitudes for one block pair, as in the T2 loops of RDFMP2::form_Pab and form_Pij.
// I holds the integrals (x1 y1 | x2 y2) with x occupied and y virtual, stored [x1, y1, x2, y2]: row x1 * ny1 + y1,
// column x2 * ny2 + y2. With D = eps_x1[x1] + eps_x2[x2] - eps_y1[y1] - eps_y2[y2] and (y1<->y2) the exchange
// integral (x1 y2 | x2 y1),
//     t = (x1 y1 | x2 y2) / D                                 written over I
//     T = [2 (x1 y1 | x2 y2) - (x1 y2 | x2 y1)] / D            written to T
// The exchange integral must lie in the same block, which holds in two cases:
//     swap_outer = false: ny1 == ny2 and the y blocks coincide (occupied blocks, all virtuals; form_Pab)
//                         the exchange element is [x1, y2, x2, y1]
//     swap_outer = true:  nx1 == nx2 and the x blocks coincide (virtual blocks, all occupieds; form_Pij)
//                         the exchange element is [x2, y1, x1, y2], the same integral read the other way around
// Each thread owns an element and its exchange partner, so t can be written in place without a race.
// If e_ss and e_os are not null, the same-spin and opposite-spin energies of the block are added to them;
// that costs a stream synchronization.
void block_amplitudes(int nx1, int ny1, int nx2, int ny2, bool swap_outer, const double* eps_x1, const double* eps_y1,
                      const double* eps_x2, const double* eps_y2, double* I, double* T, double* e_ss, double* e_os,
                      cudaStream_t stream);

// y[a, i] = beta y[a, i] + alpha x[a, i] * w[a, i], where w = (eps_vir[a] - eps_occ[i]) or its inverse.
// x and y may be the same buffer (in place), since each element is read and written by the same thread.
void apply_denominator(int nvir, int nocc, bool invert, double alpha, double beta, const double* eps_occ, const double* eps_vir, const double* x, double* y, cudaStream_t stream);

// out[k, c, r] = in[k, r, c] for k < nblocks: each contiguous [nrows, ncols] block of in is transposed into the
// matching [ncols, nrows] block of out (transpose_blocks in the CUDALibrarySamples mp2-grad-1 kernels).
// out must be a separate buffer from in.
void transpose_blocks(size_t nblocks, int nrows, int ncols, const double* in, double* out, cudaStream_t stream);

// matrix[r, c] *= scales[r]
void scale_rows(int nrows, int ncols, const double* scales, double* matrix, cudaStream_t stream);

// dst[r * ld_dst + c] = alpha src[r * ncols + c]; dst points at the corner of the target block of a wider matrix
void scatter_block(int nrows, int ncols, int ld_dst, double alpha, const double* src, double* dst, cudaStream_t stream);

// matrix[d * ld + d] = value for d < count
void set_diagonal(int count, int ld, double value, double* matrix, cudaStream_t stream);

// W[p, q] = w[p, q] P[p, q], with w = eps of the occupied index in the occ-vir blocks and the average of the two elsewhere
void make_W(int nmo, int nocc, const double* eps, const double* P, double* W, cudaStream_t stream);

#endif // USING_cuEST