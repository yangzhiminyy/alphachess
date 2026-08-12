from __future__ import annotations

import array
import multiprocessing as mp
import os
import queue
import random
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional, Sequence, Tuple


class ProcessSelfPlayError(RuntimeError):
	"""A process self-play run failed after actors started doing work."""


class ProcessSelfPlayUnavailable(ProcessSelfPlayError):
	"""The process backend could not be started safely."""


class _RemoteEvaluationStopped(Exception):
	pass


@dataclass(frozen=True)
class ProcessSelfPlayOptions:
	max_batch_size: int = 8
	max_wait_ms: float = 1.0
	request_timeout_s: float = 60.0
	startup_timeout_s: float = 30.0
	shutdown_timeout_s: float = 10.0
	base_seed: Optional[int] = None
	queue_multiplier: int = 2

	def validated(self) -> "ProcessSelfPlayOptions":
		if self.max_batch_size <= 0:
			raise ValueError("max_batch_size must be positive")
		if self.max_wait_ms < 0:
			raise ValueError("max_wait_ms must be non-negative")
		if self.request_timeout_s <= 0:
			raise ValueError("request_timeout_s must be positive")
		if self.startup_timeout_s <= 0:
			raise ValueError("startup_timeout_s must be positive")
		if self.shutdown_timeout_s <= 0:
			raise ValueError("shutdown_timeout_s must be positive")
		if self.queue_multiplier <= 0:
			raise ValueError("queue_multiplier must be positive")
		return self


@dataclass(frozen=True)
class _ActorConfig:
	engine: str
	sims: int
	max_moves: int
	tau_moves: int
	tau_start: float
	tau_final: float
	resign_threshold: Optional[float]
	network_version: str
	store_planes: bool
	store_pi: bool
	request_timeout_s: float


@dataclass(frozen=True)
class _EvalRequest:
	actor_id: int
	request_id: int
	shape: Tuple[int, int, int]
	planes: bytes
	legal_actions: Tuple[int, ...]
	enqueued_ns: int


def _queue_put(
	message_queue: Any,
	message: Any,
	stop_event: Any,
	timeout_s: float,
	*,
	ignore_stop: bool = False,
) -> None:
	deadline = time.monotonic() + timeout_s
	while True:
		if stop_event.is_set() and not ignore_stop:
			raise _RemoteEvaluationStopped()
		remaining = deadline - time.monotonic()
		if remaining <= 0:
			raise TimeoutError("timed out writing an inter-process self-play message")
		try:
			message_queue.put(message, timeout=min(0.1, remaining))
			return
		except queue.Full:
			continue


def _parent_is_alive() -> bool:
	try:
		parent = mp.parent_process()
		return parent is None or parent.is_alive()
	except (AssertionError, OSError):
		return False


class _RemotePolicy:
	accepts_legal_actions = True

	def __init__(
		self,
		actor_id: int,
		network_version: str,
		request_queue: Any,
		inbox_queue: Any,
		stop_event: Any,
		request_timeout_s: float,
	) -> None:
		self.actor_id = actor_id
		self.network_version = network_version
		self.request_queue = request_queue
		self.inbox_queue = inbox_queue
		self.stop_event = stop_event
		self.request_timeout_s = request_timeout_s
		self.request_id = 0

	def __call__(self, state: Any, legal_actions: Sequence[int]):
		if self.stop_event.is_set():
			raise _RemoteEvaluationStopped()
		from . import constants as C
		from .nn import observation_planes
		import numpy as np

		planes = np.asarray(
			observation_planes(state, self.network_version),
			dtype=np.float32,
			order="C",
		).reshape(-1, C.RANKS, C.FILES)
		actions = tuple(int(action) for action in legal_actions)
		request_id = self.request_id
		self.request_id += 1
		request = _EvalRequest(
			actor_id=self.actor_id,
			request_id=request_id,
			shape=tuple(int(value) for value in planes.shape),
			planes=planes.tobytes(order="C"),
			legal_actions=actions,
			enqueued_ns=time.monotonic_ns(),
		)
		_queue_put(
			self.request_queue,
			request,
			self.stop_event,
			self.request_timeout_s,
		)

		deadline = time.monotonic() + self.request_timeout_s
		while True:
			if self.stop_event.is_set():
				raise _RemoteEvaluationStopped()
			if not _parent_is_alive():
				raise RuntimeError("self-play parent process exited")
			remaining = deadline - time.monotonic()
			if remaining <= 0:
				raise TimeoutError(
					f"actor {self.actor_id} timed out waiting for request {request_id}"
				)
			try:
				response = self.inbox_queue.get(timeout=min(0.1, remaining))
			except queue.Empty:
				continue
			kind = response[0]
			if kind == "stop":
				raise _RemoteEvaluationStopped()
			if kind not in ("eval_ok", "eval_error"):
				raise RuntimeError(f"actor {self.actor_id} received unexpected {kind!r} message")
			if int(response[1]) != request_id:
				raise RuntimeError(
					f"actor {self.actor_id} received response {response[1]} for request {request_id}"
				)
			if kind == "eval_error":
				raise RuntimeError(str(response[2]))
			probability_bytes, value = response[2], response[3]
			probabilities = array.array("f")
			probabilities.frombytes(probability_bytes)
			if len(probabilities) != len(actions):
				raise RuntimeError("remote evaluator returned the wrong probability count")
			return dict(zip(actions, map(float, probabilities))), float(value)


def _configure_actor_runtime() -> bool:
	# This executes before xq.nn/torch are imported in the spawned process.
	os.environ["CUDA_VISIBLE_DEVICES"] = ""
	os.environ.setdefault("OMP_NUM_THREADS", "1")
	os.environ.setdefault("MKL_NUM_THREADS", "1")
	import torch

	torch.set_num_threads(1)
	try:
		torch.set_num_interop_threads(1)
	except RuntimeError:
		# PyTorch permits setting this only before the first parallel operation.
		pass
	return bool(torch.cuda.is_initialized())


def _actor_main(
	actor_id: int,
	actor_config: _ActorConfig,
	request_queue: Any,
	inbox_queue: Any,
	result_queue: Any,
	stop_event: Any,
) -> None:
	current_game_id: Optional[int] = None
	try:
		cuda_initialized = _configure_actor_runtime()
		from .selfplay import SelfPlayConfig, self_play_game

		remote_policy = None
		if actor_config.engine == "mcts_nn":
			remote_policy = _RemotePolicy(
				actor_id,
				actor_config.network_version,
				request_queue,
				inbox_queue,
				stop_event,
				actor_config.request_timeout_s,
			)
		_queue_put(
			result_queue,
			("ready", actor_id, cuda_initialized),
			stop_event,
			2.0,
			ignore_stop=True,
		)

		while not stop_event.is_set():
			if not _parent_is_alive():
				return
			try:
				command = inbox_queue.get(timeout=0.1)
			except queue.Empty:
				continue
			if command[0] == "stop":
				return
			if command[0] != "run":
				raise RuntimeError(f"actor {actor_id} received unexpected command {command[0]!r}")
			current_game_id = int(command[1])
			seed = int(command[2])
			random.seed(seed)
			try:
				import numpy as np

				np.random.seed(seed & 0xFFFFFFFF)
			except ImportError:
				pass

			config = SelfPlayConfig(
				engine=actor_config.engine,
				sims=actor_config.sims,
				max_moves=actor_config.max_moves,
				tau_moves=actor_config.tau_moves,
				tau_start=actor_config.tau_start,
				tau_final=actor_config.tau_final,
				resign_threshold=actor_config.resign_threshold,
				model_path=None,
				allow_model_fallback=False,
				device="cpu",
				network_version=actor_config.network_version,
				should_stop=stop_event.is_set,
				store_planes=actor_config.store_planes,
				store_pi=actor_config.store_pi,
			)
			game = self_play_game(config, policy_fn=remote_policy)
			if game.get("aborted") or stop_event.is_set():
				_queue_put(
					result_queue,
					("stopped", actor_id, current_game_id),
					stop_event,
					2.0,
					ignore_stop=True,
				)
				return
			game["game_id"] = current_game_id
			game["seed"] = seed
			game["actor_id"] = actor_id
			_queue_put(
				result_queue,
				("game", actor_id, current_game_id, game),
				stop_event,
				actor_config.request_timeout_s,
				ignore_stop=True,
			)
			current_game_id = None
	except _RemoteEvaluationStopped:
		try:
			_queue_put(
				result_queue,
				("stopped", actor_id, current_game_id),
				stop_event,
				1.0,
				ignore_stop=True,
			)
		except BaseException:
			pass
	except BaseException as exc:
		try:
			_queue_put(
				result_queue,
				("error", actor_id, current_game_id, repr(exc), traceback.format_exc()),
				stop_event,
				2.0,
				ignore_stop=True,
			)
		except BaseException:
			pass


def _unwrap_evaluator(policy_fn: Any) -> Any:
	if policy_fn is not None and callable(getattr(policy_fn, "evaluate_tensors", None)):
		return policy_fn
	nested = getattr(policy_fn, "evaluator", None)
	if nested is not None and callable(getattr(nested, "evaluate_tensors", None)):
		return nested
	return None


def _close_queue(message_queue: Any) -> None:
	try:
		# Queue feeder threads may otherwise wait forever after a forced child
		# termination. At cleanup no pending message must be preserved.
		message_queue.cancel_join_thread()
	except (AttributeError, OSError, ValueError):
		pass
	try:
		message_queue.close()
	except (AttributeError, OSError, ValueError):
		return


def _stop_processes(
	processes: Sequence[Any],
	inboxes: Sequence[Any],
	stop_event: Any,
	shutdown_timeout_s: float,
) -> None:
	stop_event.set()
	for inbox in inboxes:
		try:
			inbox.put_nowait(("stop",))
		except (queue.Full, OSError, ValueError):
			pass
	deadline = time.monotonic() + shutdown_timeout_s
	for process in processes:
		remaining = deadline - time.monotonic()
		if remaining <= 0:
			break
		process.join(timeout=remaining)
	for process in processes:
		if process.is_alive():
			process.terminate()
	for process in processes:
		if process.is_alive():
			process.join(timeout=1.0)
	for process in processes:
		if process.is_alive() and hasattr(process, "kill"):
			process.kill()
			process.join(timeout=1.0)
	for process in processes:
		if not process.is_alive():
			try:
				process.close()
			except (OSError, ValueError):
				pass


def _actor_config(config: Any, network_version: str, request_timeout_s: float) -> _ActorConfig:
	return _ActorConfig(
		engine=str(config.engine),
		sims=int(config.sims),
		max_moves=int(config.max_moves),
		tau_moves=int(config.tau_moves),
		tau_start=float(config.tau_start),
		tau_final=float(config.tau_final),
		resign_threshold=config.resign_threshold,
		network_version=str(network_version),
		store_planes=bool(config.store_planes),
		store_pi=bool(config.store_pi),
		request_timeout_s=float(request_timeout_s),
	)


def _send_command(inbox: Any, command: tuple, stop_event: Any, timeout_s: float) -> None:
	_queue_put(inbox, command, stop_event, timeout_s)


def iter_process_self_play_games(
	config: Any,
	n_games: int,
	policy_fn: Any = None,
	workers: int = 1,
	options: Optional[ProcessSelfPlayOptions] = None,
) -> Iterable[Dict]:
	"""Run CPU MCTS actors under ``spawn`` and batch inference in the parent.

	The supplied evaluator is never serialized.  Actors receive only compact
	observations and legal action IDs, and the parent remains the sole CUDA owner.
	"""
	if n_games <= 0:
		return
	options = (options or ProcessSelfPlayOptions()).validated()
	worker_count = max(1, min(int(workers), int(n_games)))
	evaluator = _unwrap_evaluator(policy_fn)
	owned_evaluator = None
	if str(config.engine) == "mcts_nn" and evaluator is None:
		if policy_fn is not None:
			raise ProcessSelfPlayUnavailable(
				"process self-play requires a NeuralEvaluator-compatible policy"
			)
		if not config.model_path:
			raise ValueError("neural process self-play requires model_path")
		from .device import resolve_torch_device
		from .evaluator import NeuralEvaluator

		expected = None if str(config.network_version) == "auto" else str(config.network_version)
		owned_evaluator = NeuralEvaluator.from_path(
			str(config.model_path),
			resolve_torch_device(config.device),
			expected,
		)
		evaluator = owned_evaluator
	elif str(config.engine) != "mcts" and evaluator is None:
		raise ProcessSelfPlayUnavailable(f"unsupported process self-play engine {config.engine!r}")
	elif str(config.engine) == "mcts" and policy_fn is not None:
		raise ProcessSelfPlayUnavailable(
			"custom Python policy callables cannot be transferred to spawned actors"
		)

	network_version = str(getattr(evaluator, "network_version", config.network_version))
	actor_config = _actor_config(config, network_version, options.request_timeout_s)
	context = mp.get_context("spawn")
	queue_capacity = max(worker_count, worker_count * options.queue_multiplier)
	request_queue = context.Queue(maxsize=queue_capacity)
	result_queue = context.Queue(maxsize=max(worker_count * 2, 2))
	inboxes = [context.Queue(maxsize=1) for _ in range(worker_count)]
	stop_event = context.Event()
	processes = [
		context.Process(
			target=_actor_main,
			args=(actor_id, actor_config, request_queue, inboxes[actor_id], result_queue, stop_event),
			name=f"alphachess-selfplay-{actor_id}",
			daemon=True,
		)
		for actor_id in range(worker_count)
	]

	started_processes = []
	expected_exit = set()
	base_seed = (
		int(options.base_seed)
		if options.base_seed is not None
		else random.SystemRandom().randrange(0, 1 << 63)
	)
	try:
		try:
			for process in processes:
				process.start()
				started_processes.append(process)
		except BaseException as exc:
			raise ProcessSelfPlayUnavailable(f"could not spawn self-play actors: {exc}") from exc

		ready = set()
		startup_deadline = time.monotonic() + options.startup_timeout_s
		while len(ready) < worker_count:
			if config.should_stop is not None and config.should_stop():
				stop_event.set()
				return
			remaining = startup_deadline - time.monotonic()
			if remaining <= 0:
				raise ProcessSelfPlayUnavailable(
					f"only {len(ready)}/{worker_count} self-play actors became ready"
				)
			try:
				message = result_queue.get(timeout=min(0.1, remaining))
			except queue.Empty:
				for actor_id, process in enumerate(processes):
					if process.exitcode is not None and actor_id not in ready:
						raise ProcessSelfPlayUnavailable(
							f"self-play actor {actor_id} exited during startup with code {process.exitcode}"
						)
				continue
			if message[0] == "ready":
				actor_id = int(message[1])
				if bool(message[2]):
					raise ProcessSelfPlayUnavailable(
						f"self-play actor {actor_id} initialized CUDA unexpectedly"
					)
				ready.add(actor_id)
			elif message[0] == "error":
				raise ProcessSelfPlayUnavailable(
					f"self-play actor {message[1]} failed during startup: {message[3]}\n{message[4]}"
				)

		next_game_id = 0
		active_jobs: Dict[int, int] = {}
		for actor_id in range(worker_count):
			seed = base_seed + next_game_id
			_send_command(
				inboxes[actor_id],
				("run", next_game_id, seed),
				stop_event,
				options.request_timeout_s,
			)
			active_jobs[actor_id] = next_game_id
			next_game_id += 1

		completed: Dict[int, Dict] = {}
		completed_count = 0
		next_yield_id = 0
		while completed_count < n_games:
			if config.should_stop is not None and config.should_stop():
				stop_event.set()
				break

			# Completed games/errors have priority so idle actors receive another
			# job before the next inference batch is formed.
			while True:
				try:
					message = result_queue.get_nowait()
				except queue.Empty:
					break
				kind = message[0]
				if kind == "game":
					actor_id, game_id, game = int(message[1]), int(message[2]), message[3]
					if active_jobs.get(actor_id) != game_id:
						raise ProcessSelfPlayError(
							f"actor {actor_id} completed unexpected game {game_id}"
						)
					active_jobs.pop(actor_id, None)
					if game_id in completed:
						raise ProcessSelfPlayError(f"duplicate completed game {game_id}")
					completed[game_id] = game
					completed_count += 1
					if next_game_id < n_games:
						seed = base_seed + next_game_id
						_send_command(
							inboxes[actor_id],
							("run", next_game_id, seed),
							stop_event,
							options.request_timeout_s,
						)
						active_jobs[actor_id] = next_game_id
						next_game_id += 1
					else:
						_send_command(
							inboxes[actor_id],
							("stop",),
							stop_event,
							options.request_timeout_s,
						)
						expected_exit.add(actor_id)
				elif kind == "error":
					stop_event.set()
					metrics = getattr(evaluator, "metrics", None)
					if metrics is not None and callable(getattr(metrics, "record_error", None)):
						metrics.record_error()
					raise ProcessSelfPlayError(
						f"self-play actor {message[1]} failed in game {message[2]}: "
						f"{message[3]}\n{message[4]}"
					)
				elif kind == "stopped":
					active_jobs.pop(int(message[1]), None)
				elif kind != "ready":
					raise ProcessSelfPlayError(f"unexpected actor result message {kind!r}")

			while next_yield_id in completed:
				game = completed.pop(next_yield_id)
				next_yield_id += 1
				yield game

			if completed_count >= n_games or stop_event.is_set():
				break

			try:
				first_request = request_queue.get(timeout=0.01)
			except queue.Empty:
				first_request = None
			if first_request is not None:
				batch = [first_request]
				deadline = time.perf_counter() + max(0.0, options.max_wait_ms) / 1000.0
				while len(batch) < options.max_batch_size:
					remaining = deadline - time.perf_counter()
					if remaining <= 0:
						break
					try:
						batch.append(request_queue.get(timeout=remaining))
					except queue.Empty:
						break

				if evaluator is None:
					raise ProcessSelfPlayError("received a neural request without a parent evaluator")
				try:
					import torch

					tensors = []
					legal_actions = []
					queue_waits = []
					for request in batch:
						if not isinstance(request, _EvalRequest):
							raise ValueError("invalid inference request payload")
						expected_bytes = 4
						for dimension in request.shape:
							expected_bytes *= int(dimension)
						if len(request.shape) != 3 or len(request.planes) != expected_bytes:
							raise ValueError(
								f"actor {request.actor_id} sent an invalid observation shape"
							)
						if any(action < 0 or action >= 8100 for action in request.legal_actions):
							raise ValueError(f"actor {request.actor_id} sent an invalid legal action")
						tensor = torch.frombuffer(bytearray(request.planes), dtype=torch.float32)
						tensors.append(tensor.reshape(request.shape))
						legal_actions.append(request.legal_actions)
						queue_waits.append(
							max(0.0, (time.monotonic_ns() - request.enqueued_ns) / 1_000_000_000.0)
						)
					results = evaluator.evaluate_tensors(
						tensors,
						legal_actions,
						queue_waits=queue_waits,
					)
				except BaseException as exc:
					stop_event.set()
					for request in batch:
						try:
							inboxes[request.actor_id].put_nowait(
								("eval_error", request.request_id, repr(exc))
							)
						except (queue.Full, OSError, ValueError):
							pass
					raise ProcessSelfPlayError(f"parent neural evaluator failed: {exc}") from exc

				for request, (priors, value) in zip(batch, results):
					probabilities = array.array(
						"f",
						(float(priors.get(action, 0.0)) for action in request.legal_actions),
					)
					_send_command(
						inboxes[request.actor_id],
						("eval_ok", request.request_id, probabilities.tobytes(), float(value)),
						stop_event,
						options.request_timeout_s,
					)

			for actor_id, process in enumerate(processes):
				if process.exitcode is None:
					continue
				if actor_id in expected_exit and actor_id not in active_jobs:
					continue
				stop_event.set()
				raise ProcessSelfPlayError(
					f"self-play actor {actor_id} exited unexpectedly with code {process.exitcode}"
				)
	finally:
		_stop_processes(started_processes, inboxes, stop_event, options.shutdown_timeout_s)
		_close_queue(request_queue)
		_close_queue(result_queue)
		for inbox in inboxes:
			_close_queue(inbox)
		if owned_evaluator is not None:
			owned_evaluator.close()


def process_backend_compatible(config: Any, policy_fn: Any, workers: int) -> bool:
	"""Return whether ``auto`` may safely select the spawned backend."""
	if int(workers) <= 1:
		return False
	if str(config.engine) == "mcts":
		return policy_fn is None
	if str(config.engine) != "mcts_nn":
		return False
	return policy_fn is None or _unwrap_evaluator(policy_fn) is not None
