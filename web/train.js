const { useState, useEffect } = React;

function parseNumberList(value, parser){
	return value.split(',').map(item => item.trim()).filter(Boolean).map(parser);
}

function formatNumber(value, digits = 3){
	if (value === null || value === undefined || value === '') return '-';
	const number = Number(value);
	return Number.isFinite(number) ? number.toFixed(digits) : '-';
}

function validateTrainingConfig(config){
	const fractions = [
		config.decisive_replay_fraction,
		config.repetition_replay_fraction,
		config.move_limit_replay_fraction,
		config.other_draw_replay_fraction
	];
	if (fractions.some(value => value < 0 || value > 1) || fractions.reduce((a, b) => a + b, 0) <= 0){
		return 'Replay 分层比例必须位于 0–1，且至少有一项大于 0。';
	}
	const lengths = [
		config.arena_checkpoints.length,
		config.arena_accept_thresholds.length,
		config.arena_reject_thresholds.length
	];
	if (!lengths[0] || !lengths.every(length => length === lengths[0])){
		return 'Arena 检查点、接受阈值和拒绝阈值的数量必须一致。';
	}
	if (config.arena_checkpoints.some((games, index) => games <= 0 || games % 2 !== 0 || (index > 0 && games <= config.arena_checkpoints[index - 1]))){
		return 'Arena 检查点必须是严格递增的正偶数。';
	}
	if (config.network_version === 'v4' && config.model_path === config.bootstrap_model_path){
		return 'v4.1 输出模型不能与 bootstrap 模型使用同一路径。';
	}
	return null;
}

function TrainControl(){
	const [baseUrl, setBaseUrl] = useState('http://127.0.0.1:8000');
	const [status, setStatus] = useState(null);
	const [config, setConfig] = useState({
		games_per_batch: 32,
		sims_per_move: 100,
		max_moves: 150,
		tau_moves: 30,
		tau_start: 1.0,
		tau_final: 0.25,
		selfplay_workers: 6,
		selfplay_backend: 'auto',
		inference_batch_size: 8,
		inference_wait_ms: 1.0,
		inference_request_timeout_s: 30.0,
		worker_shutdown_timeout_s: 10.0,
		train_epochs: 1,
		train_batch_size: 128,
		train_lr: 0.0003,
		train_min_lr: 0.00003,
		train_weight_decay: 0.0001,
		train_warmup_steps: 500,
		train_decay_steps: 20000,
		gradient_clip_norm: 1.0,
		validation_fraction: 0.10,
		validation_seed: 20260812,
		allow_legacy_validation: false,
		early_stopping_patience: 3,
		early_stopping_min_delta: 0.001,
		max_iterations: 100,
		network_version: 'v4',
		model_path: 'models/v4_1/latest.pt',
		data_dir: 'data/selfplay_v4_1',
		bootstrap_model_path: 'models/v4/latest.pt',
		use_nn: true,
		replay_window_files: 50,
		replay_max_samples: 80000,
		replay_max_positions_per_game: 64,
		decisive_replay_fraction: 0.4,
		repetition_replay_fraction: 0.3,
		move_limit_replay_fraction: 0.15,
		other_draw_replay_fraction: 0.15,
		move_limit_value_weight: 0.05,
		mirror_probability: 0.5,
		arena_games: 96,
		arena_sims: 100,
		arena_interval_batches: 4,
		arena_workers: 6,
		arena_seed: 20260812,
		arena_openings_path: null,
		arena_checkpoints: [16, 32, 96],
		arena_accept_thresholds: [0.65, 0.60, 0.55],
		arena_reject_thresholds: [0.35, 0.40, 0.55],
		arena_confidence_z: 1.6448536269514722,
		promotion_threshold: 0.55,
		warmup_generations: 0,
		generation_dir: 'models/v4_1/generations',
		arena_history_path: 'models/v4_1/arena_history.jsonl',
		run_manifest_path: 'models/v4_1/run_manifest.json',
		rejected_dir: 'models/v4_1/rejected',
		device: 'cuda'
	});

	async function api(path, opts){
		const res = await fetch(`${baseUrl}${path}`, opts);
		if (!res.ok) throw new Error(await res.text());
		return res.json();
	}

	async function fetchStatus(){
		try {
			const data = await api('/api/train/status');
			setStatus(data);
		} catch(e){
			console.error('获取状态失败:', e);
		}
	}

	async function startTraining(){
		try {
			const validationError = validateTrainingConfig(config);
			if (validationError) {
				alert(validationError);
				return;
			}
			const response = await api('/api/train/start', {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(config)
			});
			setConfig(previous => ({...previous, arena_games: response.config.arena_games}));
			fetchStatus();
		} catch(e){
			alert('启动失败: ' + e.message);
		}
	}

	async function stopTraining(){
		try {
			await api('/api/train/stop', { method: 'POST' });
			fetchStatus();
		} catch(e){
			alert('停止失败: ' + e.message);
		}
	}

	useEffect(() => {
		fetchStatus();
		const timer = setInterval(fetchStatus, 2000);
		return () => clearInterval(timer);
	}, [baseUrl]);

	const running = status && status.running;

	return (
		<div className="app">
			<div style={{display:'flex', justifyContent:'space-between', alignItems:'center', marginBottom:16}}>
				<h1 style={{margin:0}}>训练控制台</h1>
				<div style={{display:'flex', gap:8}}>
					<a href="./index.html" style={{textDecoration:'none'}}>
						<button>返回对局</button>
					</a>
					<a href="./model.html" style={{textDecoration:'none'}}>
						<button>模型查看器</button>
					</a>
				</div>
			</div>

			<div style={{display:'grid', gridTemplateColumns:'1fr 1fr', gap:16}}>
				<div className="card">
					<h3>训练配置</h3>
					<div style={{marginBottom:12, padding:10, background:'#ecfdf5', border:'1px solid #a7f3d0', borderRadius:6, color:'#065f46'}}>
						<strong>v4.1 隔离运行：</strong>输出写入 <code>models/v4_1</code> 和 <code>data/selfplay_v4_1</code>；
						现有 <code>models/v4</code> 仅作为 bootstrap，不会被覆盖。
					</div>
					<div style={{display:'grid', gap:8}}>
						<label>
							每批对局数: 
							<input type="number" min={1} max={100} value={config.games_per_batch} onChange={e=>setConfig({...config, games_per_batch: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							每步模拟数: 
							<input type="number" min={10} max={1000} value={config.sims_per_move} onChange={e=>setConfig({...config, sims_per_move: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							最大步数/局: 
							<input type="number" min={50} max={512} value={config.max_moves} onChange={e=>setConfig({...config, max_moves: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							高温探索步数:
							<input type="number" min={0} max={512} value={config.tau_moves} onChange={e=>setConfig({...config, tau_moves: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							前期温度:
							<input type="number" min={0} step={0.05} value={config.tau_start} onChange={e=>setConfig({...config, tau_start: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							后期温度:
							<input type="number" min={0} step={0.05} value={config.tau_final} onChange={e=>setConfig({...config, tau_final: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							并发自对弈数:
							<input type="number" min={1} max={64} value={config.selfplay_workers} onChange={e=>setConfig({...config, selfplay_workers: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							Self-play backend:
							<select value={config.selfplay_backend} onChange={e=>setConfig({...config, selfplay_backend: e.target.value})} disabled={running}>
								<option value="auto">auto (process preferred)</option>
								<option value="process">process</option>
								<option value="thread">thread fallback</option>
							</select>
						</label>
						<label>
							GPU 推理批量:
							<input type="number" min={1} max={64} value={config.inference_batch_size} onChange={e=>setConfig({...config, inference_batch_size: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							GPU 聚批等待（毫秒）:
							<input type="number" min={0} step={0.5} value={config.inference_wait_ms} onChange={e=>setConfig({...config, inference_wait_ms: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							推理请求超时（秒）:
							<input type="number" min={1} step={1} value={config.inference_request_timeout_s} onChange={e=>setConfig({...config, inference_request_timeout_s: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							Worker 关闭超时（秒）:
							<input type="number" min={1} step={1} value={config.worker_shutdown_timeout_s} onChange={e=>setConfig({...config, worker_shutdown_timeout_s: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							训练轮数/批: 
							<input type="number" min={1} max={50} value={config.train_epochs} onChange={e=>setConfig({...config, train_epochs: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							训练批大小: 
							<input type="number" min={8} max={256} value={config.train_batch_size} onChange={e=>setConfig({...config, train_batch_size: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							学习率: 
							<input type="number" step="0.0001" min={0.0001} max={0.1} value={config.train_lr} onChange={e=>setConfig({...config, train_lr: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							Validation fraction:
							<input type="number" step={0.05} min={0} max={0.5} value={config.validation_fraction} onChange={e=>setConfig({...config, validation_fraction: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							最小学习率:
							<input type="number" step={0.00001} min={0} value={config.train_min_lr} onChange={e=>setConfig({...config, train_min_lr: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							Weight decay:
							<input type="number" step={0.0001} min={0} value={config.train_weight_decay} onChange={e=>setConfig({...config, train_weight_decay: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							Warmup / decay steps:
							<input type="number" min={0} value={config.train_warmup_steps} onChange={e=>setConfig({...config, train_warmup_steps: parseInt(e.target.value)})} disabled={running} />
							{' / '}
							<input type="number" min={1} value={config.train_decay_steps} onChange={e=>setConfig({...config, train_decay_steps: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							梯度裁剪范数:
							<input type="number" step={0.1} min={0.1} value={config.gradient_clip_norm} onChange={e=>setConfig({...config, gradient_clip_norm: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							Validation seed:
							<input type="number" value={config.validation_seed} onChange={e=>setConfig({...config, validation_seed: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label style={{display:'flex', alignItems:'center', gap:8}}>
							<input type="checkbox" checked={config.allow_legacy_validation} onChange={e=>setConfig({...config, allow_legacy_validation: e.target.checked})} disabled={running} />
							允许无稳定 game ID 的旧数据进入验证集
						</label>
						<label>
							Early stopping patience / min delta:
							<input type="number" min={1} value={config.early_stopping_patience} onChange={e=>setConfig({...config, early_stopping_patience: parseInt(e.target.value)})} disabled={running} />
							{' / '}
							<input type="number" min={0} step={0.0001} value={config.early_stopping_min_delta} onChange={e=>setConfig({...config, early_stopping_min_delta: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							最大迭代数: 
							<input type="number" min={1} max={1000} value={config.max_iterations} onChange={e=>setConfig({...config, max_iterations: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							网络/数据版本:
							<select value={config.network_version} onChange={e=>setConfig({...config, network_version: e.target.value})} disabled={running}>
								<option value="v4">v4（推荐）</option>
								<option value="v3">v3</option>
								<option value="legacy">legacy</option>
							</select>
						</label>
						<label>
							模型路径: 
							<input type="text" value={config.model_path} onChange={e=>setConfig({...config, model_path: e.target.value})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							v4 启动模型:
							<input type="text" value={config.bootstrap_model_path || ''} onChange={e=>setConfig({...config, bootstrap_model_path: e.target.value || null})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							数据目录: 
							<input type="text" value={config.data_dir} onChange={e=>setConfig({...config, data_dir: e.target.value})} disabled={running} style={{width:'100%'}} />
						</label>
						<label style={{display:'flex', alignItems:'center', gap:8}}>
							<input type="checkbox" checked={config.use_nn} onChange={e=>setConfig({...config, use_nn: e.target.checked})} disabled={running} />
							使用神经网络自对弈 (MCTS+NN)
						</label>
						<label>
							计算设备:
							<select value={config.device} onChange={e=>setConfig({...config, device: e.target.value})} disabled={running}>
								<option value="auto">自动（优先 CUDA）</option>
								<option value="cuda">CUDA GPU</option>
								<option value="cpu">CPU</option>
							</select>
						</label>
						<label>
							Replay 文件窗口:
							<input type="number" min={1} value={config.replay_window_files} onChange={e=>setConfig({...config, replay_window_files: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							Replay 最大样本数:
							<input type="number" min={1} value={config.replay_max_samples} onChange={e=>setConfig({...config, replay_max_samples: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							Max positions per game:
							<input type="number" min={1} value={config.replay_max_positions_per_game} onChange={e=>setConfig({...config, replay_max_positions_per_game: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							决胜样本目标比例:
							<input type="number" min={0} max={1} step={0.05} value={config.decisive_replay_fraction} onChange={e=>setConfig({...config, decisive_replay_fraction: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							重复和棋目标比例:
							<input type="number" min={0} max={1} step={0.05} value={config.repetition_replay_fraction} onChange={e=>setConfig({...config, repetition_replay_fraction: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							步数截断目标比例:
							<input type="number" min={0} max={1} step={0.05} value={config.move_limit_replay_fraction} onChange={e=>setConfig({...config, move_limit_replay_fraction: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							其他和棋目标比例:
							<input type="number" min={0} max={1} step={0.05} value={config.other_draw_replay_fraction} onChange={e=>setConfig({...config, other_draw_replay_fraction: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							Move-limit value weight:
							<input type="number" min={0} max={1} step={0.05} value={config.move_limit_value_weight} onChange={e=>setConfig({...config, move_limit_value_weight: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							Mirror probability:
							<input type="number" min={0} max={1} step={0.05} value={config.mirror_probability} onChange={e=>setConfig({...config, mirror_probability: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							Arena 最大局数（0=关闭门控）:
							<input type="number" min={0} value={config.arena_games} onChange={e=>setConfig({...config, arena_games: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							评测每步模拟数:
							<input type="number" min={1} value={config.arena_sims} onChange={e=>setConfig({...config, arena_sims: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							Arena interval (training batches):
							<input type="number" min={1} value={config.arena_interval_batches} onChange={e=>setConfig({...config, arena_interval_batches: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							Arena workers:
							<input type="number" min={1} max={32} value={config.arena_workers} onChange={e=>setConfig({...config, arena_workers: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							Arena seed:
							<input type="number" value={config.arena_seed} onChange={e=>setConfig({...config, arena_seed: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							固定开局文件（留空使用内置 v1）:
							<input type="text" value={config.arena_openings_path || ''} onChange={e=>setConfig({...config, arena_openings_path: e.target.value || null})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							累计检查点（逗号分隔）:
							<input type="text" value={config.arena_checkpoints.join(', ')} onChange={e=>setConfig({...config, arena_checkpoints: parseNumberList(e.target.value, value => parseInt(value))})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							接受阈值（逗号分隔）:
							<input type="text" value={config.arena_accept_thresholds.join(', ')} onChange={e=>setConfig({...config, arena_accept_thresholds: parseNumberList(e.target.value, value => parseFloat(value))})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							拒绝阈值（逗号分隔）:
							<input type="text" value={config.arena_reject_thresholds.join(', ')} onChange={e=>setConfig({...config, arena_reject_thresholds: parseNumberList(e.target.value, value => parseFloat(value))})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							单侧置信界 z 值:
							<input type="number" min={0.1} step={0.01} value={config.arena_confidence_z} onChange={e=>setConfig({...config, arena_confidence_z: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							晋级得分阈值:
							<input type="number" min={0} max={1} step={0.01} value={config.promotion_threshold} onChange={e=>setConfig({...config, promotion_threshold: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							自动晋级预热代数:
							<input type="number" min={0} value={config.warmup_generations} onChange={e=>setConfig({...config, warmup_generations: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							代际快照目录:
							<input type="text" value={config.generation_dir} onChange={e=>setConfig({...config, generation_dir: e.target.value})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							Arena 历史文件:
							<input type="text" value={config.arena_history_path} onChange={e=>setConfig({...config, arena_history_path: e.target.value})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							运行清单文件:
							<input type="text" value={config.run_manifest_path} onChange={e=>setConfig({...config, run_manifest_path: e.target.value})} disabled={running} style={{width:'100%'}} />
						</label>
						<label>
							拒绝候选归档目录:
							<input type="text" value={config.rejected_dir} onChange={e=>setConfig({...config, rejected_dir: e.target.value})} disabled={running} style={{width:'100%'}} />
						</label>
					</div>

					<div style={{marginTop:16, display:'flex', gap:8}}>
						{!running && (
							<button className="primary" onClick={startTraining}>启动训练循环</button>
						)}
						{running && (
							<button style={{background:'#ef4444', color:'#fff'}} onClick={stopTraining}>停止训练</button>
						)}
					</div>
				</div>

				<div className="card">
					<h3>训练状态</h3>
					{status && (
						<div style={{display:'grid', gap:8}}>
							<div>
								<strong>状态: </strong>
								<span style={{color: status.running ? '#22c55e' : '#6b7280', fontWeight:600}}>
									{status.running ? '🟢 运行中' : '⚪ 已停止'}
								</span>
							</div>
							<div><strong>迭代次数:</strong> {status.iteration}</div>
							<div><strong>模型代数:</strong> {status.generation}</div>
							<div><strong>当前阶段:</strong> {status.phase || '-'}</div>
							<div><strong>本批进度:</strong> {status.batch_games_completed || 0}/{status.batch_games_total || 0}</div>
							<div><strong>总对局数:</strong> {status.games_played}</div>
							<div><strong>总样本数:</strong> {status.samples_collected}</div>
							<div><strong>Replay 样本数:</strong> {status.replay_samples}</div>
							<div><strong>Replay 对局数:</strong> {status.replay_games || 0}</div>
							<div><strong>Replay 决胜/和棋:</strong> {status.replay_decisive_samples || 0}/{status.replay_draw_samples || 0}</div>
							<div><strong>决胜采样目标:</strong> {((status.decisive_replay_fraction || 0) * 100).toFixed(0)}%</div>
							<div><strong>Replay 加载/准备:</strong> {formatNumber(status.replay_load_seconds, 2)}s / {formatNumber(status.replay_prepare_seconds, 2)}s</div>
							<div><strong>原始 Replay 分布:</strong> <code>{JSON.stringify(status.replay_raw_distribution || {})}</code></div>
							<div><strong>采样 Replay 分布:</strong> <code>{JSON.stringify(status.replay_sampled_distribution || {})}</code></div>
							<div><strong>自对弈速度:</strong> {formatNumber(status.positions_per_second, 2)} positions/s</div>
							<div><strong>Self-play backend:</strong> {status.effective_selfplay_backend || '-'}</div>
							<div><strong>推理批量（平均/最大）:</strong> {formatNumber(status.evaluator_metrics && status.evaluator_metrics.average_batch_size, 2)} / {(status.evaluator_metrics && status.evaluator_metrics.max_batch_size) || '-'}</div>
							<div><strong>推理吞吐:</strong> {formatNumber(status.evaluator_metrics && status.evaluator_metrics.positions_per_second, 1)} positions/s</div>
							<div><strong>推理耗时（forward/post）:</strong> {formatNumber(status.evaluator_metrics && status.evaluator_metrics.forward_seconds, 2)}s / {formatNumber(status.evaluator_metrics && status.evaluator_metrics.postprocessing_seconds, 2)}s</div>
							<div><strong>队列等待（平均/最大）:</strong> {formatNumber(status.evaluator_metrics && status.evaluator_metrics.average_queue_wait_ms, 2)}ms / {formatNumber(status.evaluator_metrics && status.evaluator_metrics.max_queue_wait_ms, 2)}ms</div>
							<div><strong>推理异常（timeout/error/live）:</strong> {(status.evaluator_metrics && status.evaluator_metrics.timeouts) || 0}/{(status.evaluator_metrics && status.evaluator_metrics.errors) || 0}/{String(Boolean(status.evaluator_metrics && status.evaluator_metrics.live))}</div>
							<div><strong>Batch 分布:</strong> <code>{JSON.stringify((status.evaluator_metrics && status.evaluator_metrics.batch_size_histogram) || {})}</code></div>
							<div><strong>和棋原因:</strong> <code>{JSON.stringify(status.draw_causes || {})}</code></div>
							<div><strong>最近损失:</strong> {formatNumber(status.last_train_loss, 4)}</div>
							<div><strong>Train metrics:</strong> <code>{JSON.stringify(status.train_metrics || {})}</code></div>
							<div><strong>Validation metrics:</strong> <code>{JSON.stringify(status.validation_metrics || {})}</code></div>
							<div><strong>Learner state:</strong> <code>{JSON.stringify(status.learner_state || {})}</code></div>
							<div><strong>当前模型:</strong> <code>{status.current_model}</code></div>
							<div><strong>计算设备:</strong> <code>{status.active_device || status.requested_device || '-'}</code> {status.device_name || ''}</div>
							<div><strong>候选模型:</strong> <code>{status.candidate_model || '-'}</code></div>
							<div><strong>候选累计训练批次:</strong> {status.candidate_batches || 0}</div>
							<div><strong>候选得分:</strong> {formatNumber(status.candidate_score, 3)}</div>
							<div><strong>最近晋级:</strong> {status.promoted == null ? '-' : (status.promoted ? '是' : '否')}</div>
							<div><strong>最近 Arena:</strong> <code>{JSON.stringify(status.last_arena_result || {})}</code></div>
							<div><strong>Arena decision:</strong> <code>{JSON.stringify(status.arena_decision || {})}</code></div>
							{status.error && <div style={{color:'#dc2626'}}><strong>错误:</strong> {status.error}</div>}
							<div style={{marginTop:8, padding:8, background:'#f3f4f6', borderRadius:4, fontFamily:'monospace', fontSize:12}}>
								{status.message || '等待中...'}
							</div>
						</div>
					)}
				</div>
			</div>

			<div className="card" style={{marginTop:16}}>
				<h3>说明</h3>
				<ul style={{lineHeight:1.8, color:'#6b7280'}}>
					<li><strong>训练流程：</strong>稳定冠军自对弈 → 分层 Replay → 持久候选训练 → 周期性成对 Arena → 有统计证据后晋级</li>
					<li><strong>独立路径：</strong>v4.1 默认只写入 <code>models/v4_1</code> 与 <code>data/selfplay_v4_1</code>，保留 generation 17 基线。</li>
					<li><strong>进程自对弈：</strong><code>auto</code> 优先使用 CPU actor 进程，由父进程中的单一 CUDA evaluator 批量推理；失败时可显式切回 <code>thread</code>。</li>
					<li><strong>截断局：</strong>步数上限局继续贡献 policy，但 value 默认仅使用 0.05 权重，避免把未知结果当成确定和棋。</li>
					<li><strong>Arena：</strong>默认每 4 个训练批次评估，使用固定开局换色配对和 16/32/96 局顺序门禁；设置评测局数为 0 才会关闭门控。</li>
					<li><strong>默认训练：</strong>每批 32 局、6 个 actor、1 个 epoch；以 positions/s、平均推理 batch 和验证集指标判断健康度。</li>
					<li><strong>自动更新：</strong>页面每 2 秒刷新一次状态</li>
				</ul>
			</div>
		</div>
	);
}

ReactDOM.createRoot(document.getElementById('root')).render(<TrainControl />);

