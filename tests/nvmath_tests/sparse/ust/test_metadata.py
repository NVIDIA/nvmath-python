# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from nvmath.sparse.ust._utils import compress_metadata, uncompress_metadata


class TestMetaDataCompression:
    """Test suite for compress_metadata and uncompress_metadata functions."""

    def test_basic_compression_numpy(self):
        """Test basic compression with numpy array."""
        data = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
        original_data = data.copy()

        # Compress: 8 values with 4 bits each should fit in an int32.
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 4  # 32 bits / 8 = 4 bytes
        assert len(data) == len(original_data)  # Array length unchanged
        assert data[0] == ((0 << 0) | (1 << 4) | (2 << 8) | (3 << 12) | (4 << 16) | (5 << 20) | (6 << 24) | (7 << 28))

    def test_basic_decompression_numpy(self):
        """Test basic/decompression with numpy array."""
        data = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
        original_data = data.copy()

        # Compress and then uncompress.
        compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert np.array_equal(data, original_data)

    def test_roundtrip_numpy(self):
        """Test compression/decompression round-trip."""
        test_cases = [
            np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32),
            np.array([15, 14, 13, 12, 11, 10, 9, 8], dtype=np.int32),
            np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32),
            np.array([15] * 16, dtype=np.int32),
            np.array([0] * 20, dtype=np.int32),
            np.array([], dtype=np.int32),
        ]

        # Compress and then uncompress.
        for original_data in test_cases:
            data = original_data.copy()
            compress_metadata(data, data_bits=32, encoded_bits=4)
            uncompress_metadata(data, data_bits=32, encoded_bits=4)
            assert np.array_equal(data, original_data), f"Round-trip failed for {original_data}"

    def test_multiple_roundtrips_numpy(self):
        """Test multiple compression/decompression cycles."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.int32)
        original_data = data.copy()

        # Multiple round-trips should preserve data.
        for _ in range(5):
            compress_metadata(data, data_bits=32, encoded_bits=4)
            uncompress_metadata(data, data_bits=32, encoded_bits=4)
            assert np.array_equal(data, original_data)

    def test_different_bit_configurations(self):
        """Test different data_bits and encoded_bits combinations."""
        test_configs = [
            (32, 4),  # 8 values per int32
            (32, 8),  # 4 values per int32
            (32, 16),  # 2 values per int32
            (64, 4),  # 16 values per int64
            (64, 8),  # 8 values per int64
            (64, 16),  # 4 values per int64
            (64, 32),  # 2 values per int64
        ]

        for data_bits, encoded_bits in test_configs:
            dtype = np.int32 if data_bits == 32 else np.int64
            max_val = (1 << encoded_bits) - 1
            data = np.array([i % (max_val + 1) for i in range(255)], dtype=dtype)
            original_data = data.copy()
            compress_metadata(data, data_bits=data_bits, encoded_bits=encoded_bits)
            uncompress_metadata(data, data_bits=data_bits, encoded_bits=encoded_bits)
            assert np.array_equal(data, original_data), f"Failed for data_bits={data_bits}, encoded_bits={encoded_bits}"

    def test_edge_case_empty_array(self):
        """Test compression with an empty array."""
        data = np.array([], dtype=np.int32)
        original_data = data.copy()
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 0
        assert np.array_equal(data, original_data)
        assert len(data) == 0

    def test_edge_case_single_element(self):
        """Test compression with a single element."""
        data = np.array([7], dtype=np.int32)
        original_data = data.copy()
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 4  # rounded up to 4 bytes in one int32
        assert np.array_equal(data, original_data)

    def test_edge_case_exact_multiple(self):
        """Test when data length is exact multiple of packing ratio."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
        original_data = data.copy()
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 4
        assert np.array_equal(data, original_data)

    def test_edge_case_non_multiple(self):
        """Test when data length is not a multiple of packing ratio."""
        data = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32)
        original_data = data.copy()
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 8  # rounded up to 8 bytes in two int32s
        assert np.array_equal(data, original_data)

    def test_max_values(self):
        """Test with maximum values for given bit width."""
        data = np.array([15, 15, 15, 15, 0, 0, 0, 0], dtype=np.int32)
        original_data = data.copy()
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 4
        assert np.array_equal(data, original_data)

    def test_mixed_values(self):
        """Test with mixed small and large values within bit range."""
        data = np.array([0, 15, 7, 3, 12, 1, 14, 8, 5, 10], dtype=np.int32)
        original_data = data.copy()
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 8
        assert np.array_equal(data, original_data)

    def test_compression_size_reduction1(self):
        """Verify that compression actually reduces size."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=np.int32)
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 8  # ceil(15/8) * 4 bytes = 2 * 4 = 8 bytes

    def test_compression_size_reduction2(self):
        """Verify that compression actually reduces size."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], dtype=np.int32)
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 8  # ceil(16/8) * 4 bytes = 2 * 4 = 8 bytes

    def test_compression_size_reduction3(self):
        """Verify that compression actually reduces size."""
        data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17], dtype=np.int32)
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_len == 12  # ceil(17/8) * 4 bytes = 3 * 4 = 12 bytes

    @pytest.mark.parametrize("length", [1, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 100])
    def test_various_lengths(self, length):
        """Test compression/decompression with various data lengths."""
        data = np.array([i % 16 for i in range(length)], dtype=np.int32)
        original_data = data.copy()
        compressed_len = compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        expected_len = ((data.size + 7) // 8) * 4
        assert compressed_len == expected_len
        assert np.array_equal(data, original_data)

    def test_cupy_backend(self):
        """Test with CuPy arrays."""
        cp = pytest.importorskip("cupy")
        data = cp.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32)
        original_data = data.copy()
        compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert cp.array_equal(data, original_data)

    def test_torch_backend(self):
        """Test with PyTorch tensors on GPU."""
        torch = pytest.importorskip("torch")
        data = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.int32).cuda()
        original_data = data.clone()
        compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert torch.equal(data, original_data)

    def test_torch_cpu_backend(self):
        """Test with PyTorch tensors on CPU."""
        torch = pytest.importorskip("torch")
        data = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.int32)
        original_data = data.clone()
        compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert torch.equal(data, original_data)

    def test_int64_dtype(self):
        """Test with int64 data type."""
        data = np.array([0, 1, 2, 3], dtype=np.int64)
        original_data = data.copy()
        compressed_len = compress_metadata(data, data_bits=64, encoded_bits=4)
        uncompress_metadata(data, data_bits=64, encoded_bits=4)
        assert compressed_len == 8  # rounded up to 8 bytes
        assert np.array_equal(data, original_data)

    def test_sequential_compressions(self):
        """Test that we can compress different arrays sequentially."""
        data1 = np.array([1, 2, 3, 4], dtype=np.int32)
        data2 = np.array([5, 6, 7, 8, 9, 10], dtype=np.int32)
        data3 = np.array([11, 12, 13, 14, 15, 0, 1], dtype=np.int32)
        original1 = data1.copy()
        original2 = data2.copy()
        original3 = data3.copy()
        compress_metadata(data1, data_bits=32, encoded_bits=4)
        compress_metadata(data2, data_bits=32, encoded_bits=4)
        compress_metadata(data3, data_bits=32, encoded_bits=4)
        uncompress_metadata(data1, data_bits=32, encoded_bits=4)
        uncompress_metadata(data2, data_bits=32, encoded_bits=4)
        uncompress_metadata(data3, data_bits=32, encoded_bits=4)
        assert np.array_equal(data1, original1)
        assert np.array_equal(data2, original2)
        assert np.array_equal(data3, original3)

    def test_alternating_compress_decompress(self):
        """Test alternating compression and decompression operations."""
        data1 = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
        data2 = np.array([7, 8, 9, 10, 11, 12], dtype=np.int32)
        original1 = data1.copy()
        original2 = data2.copy()
        compress_metadata(data1, data_bits=32, encoded_bits=4)
        compress_metadata(data2, data_bits=32, encoded_bits=4)
        uncompress_metadata(data1, data_bits=32, encoded_bits=4)
        compress_metadata(data1, data_bits=32, encoded_bits=4)
        uncompress_metadata(data2, data_bits=32, encoded_bits=4)
        uncompress_metadata(data1, data_bits=32, encoded_bits=4)
        assert np.array_equal(data1, original1)
        assert np.array_equal(data2, original2)

    @pytest.mark.parametrize("length", [1024, 1024 * 4])
    def test_large_array(self, length):
        """Test with a larger array."""
        data = np.array([i % 16 for i in range(length)], dtype=np.int32)
        original_data = data.copy()
        compressed_length = compress_metadata(data, data_bits=32, encoded_bits=4)
        uncompress_metadata(data, data_bits=32, encoded_bits=4)
        assert compressed_length == ((length + 7) // 8) * 4
        assert np.array_equal(data, original_data)

    def test_8bit_encoding(self):
        """Test with 8-bit encoding."""
        data = np.array([0, 50, 100, 150, 200, 255, 128, 64], dtype=np.int32)
        original_data = data.copy()
        compressed_length = compress_metadata(data, data_bits=32, encoded_bits=8)
        uncompress_metadata(data, data_bits=32, encoded_bits=8)
        assert compressed_length == 8
        assert np.array_equal(data, original_data)

    def test_16bit_encoding(self):
        """Test with 16-bit encoding."""
        data = np.array([0, 100, 1000, 10000, 65535, 32768], dtype=np.int32)
        original_data = data.copy()
        compressed_length = compress_metadata(data, data_bits=32, encoded_bits=16)
        uncompress_metadata(data, data_bits=32, encoded_bits=16)
        assert compressed_length == 12
        assert np.array_equal(data, original_data)
