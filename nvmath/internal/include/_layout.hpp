// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
//
// SPDX-License-Identifier: Apache-2.0

#ifndef NVMATH_LAYOUT_HPP
#define NVMATH_LAYOUT_HPP

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <vector>
#include <bitset>
#include <cstdint>
#include <type_traits>

#define STRIDED_LAYOUT_MAX_NDIM 64
#define STRIDED_LAYOUT_AXES_MASK_ALL 0xFFFFFFFFFFFFFFFFULL

namespace nvmath_strided_layout {

typedef uint64_t axes_mask_t;
static_assert(sizeof(axes_mask_t) * 8 == STRIDED_LAYOUT_MAX_NDIM, "axes_mask_t must be exactly STRIDED_LAYOUT_MAX_NDIM bits wide");
typedef int64_t extent_t;
typedef int64_t stride_t;
typedef uint64_t ustride_t;
typedef int32_t axis_t;
typedef std::vector<stride_t> extents_strides_mem_t;
typedef std::vector<axis_t> axis_vec_t;

template <typename T>
void _swap(T &a, T &b) noexcept { std::swap(a, b); }

template <typename T>
typename std::enable_if<std::is_unsigned<T>::value, T>::type _uabs(T a) noexcept {
    return a;
}

/**
 * @brief Computes the absolute value of an integer,
 *        returned as corresponding unsigned integer type.
 */
template <typename T>
typename std::enable_if<!std::is_unsigned<T>::value, typename std::make_unsigned<T>::type>::type _uabs(T a) noexcept {
  using U = typename std::make_unsigned<T>::type;
  return a >= 0 ? static_cast<U>(a) : ~static_cast<U>(a) + 1;
}

inline void _order_from_strides(axis_vec_t &indices, const extent_t *shape,
                                const stride_t *strides, int ndim)
{
    indices.resize(ndim);
    std::iota(indices.begin(), indices.end(), 0);
    if (!strides)
    {
        return;
    }
    std::sort(indices.begin(), indices.end(), [&strides, &shape](int i, int j)
              {
    const auto ustride_i = _uabs(strides[i]);
    const auto ustride_j = _uabs(strides[j]);
    if (ustride_i != ustride_j) {
      return ustride_i > ustride_j;
    }
    // Why use shape to break a tie? For example, for a layout (1, 128) : (1, 1), both
    // (1, 0) and (0, 1) are valid stride orders. But in a wild, if we request a dense
    // tensor of shape (1, 128), it would have strides (128, 1), not (1, 1).
    // In order to get (1, 128) : (1, 1) we'd need to start with dense tensor
    // of shape (128, 1) and permute it with (1, 0). In such case, looking at the
    // shape prefers (1, 0) over (0, 1).
    const auto shape_i = shape[i];
    const auto shape_j = shape[j];
    if (ustride_i != 0 && shape_i != shape_j) {
      return shape_i > shape_j;
    }
    return i < j; });
}

inline int _popcount(axes_mask_t x) {
  return std::bitset<sizeof(axes_mask_t) * 8>(x).count();
}

} // namespace nvmath_strided_layout

#endif // NVMATH_LAYOUT_HPP
