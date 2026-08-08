## 1. Device Plumbing

- [x] 1.1 Add and test the shared torch device resolver.
- [x] 1.2 Move legacy neural self-play models and observations to the resolved device.
- [x] 1.3 Use one resolved device for candidate optimization and strict arena evaluation.
- [x] 1.4 Expose requested and active device through API, Web UI, and training status.

## 2. CUDA Runtime

- [x] 2.1 Add Pascal-compatible CUDA 12.6 GPU requirements and setup documentation.
- [x] 2.2 Stop the active CPU training service safely and install the official CUDA PyTorch wheel.
- [x] 2.3 Verify CUDA discovery, allocation, model loading, and inference on the P106-100.

## 3. Verification

- [x] 3.1 Add device propagation and explicit-failure regression tests.
- [x] 3.2 Run the full unit/integration suite and Python compilation checks.
- [x] 3.3 Start the service with the GPU environment and verify a short neural self-play uses GPU memory.
- [x] 3.4 Validate OpenSpec and reconcile all tasks.
