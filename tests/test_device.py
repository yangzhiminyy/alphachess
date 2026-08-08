from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from xq.device import describe_torch_device, resolve_torch_device


class DeviceResolverTests(unittest.TestCase):
	def test_auto_uses_cpu_when_cuda_is_unavailable(self):
		with patch("torch.cuda.is_available", return_value=False):
			self.assertEqual(str(resolve_torch_device("auto")), "cpu")

	def test_explicit_cuda_does_not_fall_back(self):
		with patch("torch.cuda.is_available", return_value=False):
			with self.assertRaisesRegex(RuntimeError, "requirements-gpu.txt"):
				resolve_torch_device("cuda")

	def test_auto_selects_first_cuda_device(self):
		with (
			patch("torch.cuda.is_available", return_value=True),
			patch("torch.cuda.device_count", return_value=1),
		):
			self.assertEqual(str(resolve_torch_device("auto")), "cuda:0")

	def test_missing_cuda_index_is_rejected(self):
		with (
			patch("torch.cuda.is_available", return_value=True),
			patch("torch.cuda.device_count", return_value=1),
		):
			with self.assertRaisesRegex(RuntimeError, "does not exist"):
				resolve_torch_device("cuda:2")

	def test_cpu_description_is_stable(self):
		self.assertEqual(describe_torch_device("cpu"), ("cpu", "CPU"))

	def test_environment_is_used_without_request(self):
		with patch.dict(os.environ, {"ALPHACHESS_DEVICE": "cpu"}):
			self.assertEqual(str(resolve_torch_device(None)), "cpu")


if __name__ == "__main__":
	unittest.main()
