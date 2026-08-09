const { useState, useEffect } = React;

function TrainControl(){
	const [baseUrl, setBaseUrl] = useState('http://127.0.0.1:8000');
	const [status, setStatus] = useState(null);
	const [config, setConfig] = useState({
		games_per_batch: 10,
		sims_per_move: 100,
		max_moves: 150,
		tau_moves: 30,
		tau_start: 1.0,
		tau_final: 0.25,
		selfplay_workers: 8,
		inference_batch_size: 8,
		inference_wait_ms: 2.0,
		train_epochs: 3,
		train_batch_size: 128,
		train_lr: 0.001,
		max_iterations: 100,
		network_version: 'v3',
		model_path: 'models/v3/latest.pt',
		data_dir: 'data/v3',
		use_nn: true,
		replay_window_files: 20,
		replay_max_samples: 50000,
		arena_games: 4,
		arena_sims: 50,
		promotion_threshold: 0.55,
		warmup_generations: 3,
		device: 'auto'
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
			await api('/api/train/start', {
				method: 'POST',
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(config)
			});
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
							GPU 推理批量:
							<input type="number" min={1} max={64} value={config.inference_batch_size} onChange={e=>setConfig({...config, inference_batch_size: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							GPU 聚批等待（毫秒）:
							<input type="number" min={0} step={0.5} value={config.inference_wait_ms} onChange={e=>setConfig({...config, inference_wait_ms: parseFloat(e.target.value)})} disabled={running} />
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
							最大迭代数: 
							<input type="number" min={1} max={1000} value={config.max_iterations} onChange={e=>setConfig({...config, max_iterations: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							网络/数据版本:
							<select value={config.network_version} onChange={e=>setConfig({...config, network_version: e.target.value})} disabled={running}>
								<option value="v3">v3（推荐）</option>
								<option value="legacy">legacy</option>
							</select>
						</label>
						<label>
							模型路径: 
							<input type="text" value={config.model_path} onChange={e=>setConfig({...config, model_path: e.target.value})} disabled={running} style={{width:'100%'}} />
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
							候选评测局数（0=直接晋级）:
							<input type="number" min={0} value={config.arena_games} onChange={e=>setConfig({...config, arena_games: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							评测每步模拟数:
							<input type="number" min={1} value={config.arena_sims} onChange={e=>setConfig({...config, arena_sims: parseInt(e.target.value)})} disabled={running} />
						</label>
						<label>
							晋级得分阈值:
							<input type="number" min={0} max={1} step={0.01} value={config.promotion_threshold} onChange={e=>setConfig({...config, promotion_threshold: parseFloat(e.target.value)})} disabled={running} />
						</label>
						<label>
							自动晋级预热代数:
							<input type="number" min={0} value={config.warmup_generations} onChange={e=>setConfig({...config, warmup_generations: parseInt(e.target.value)})} disabled={running} />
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
							<div><strong>自对弈速度:</strong> {(status.positions_per_second || 0).toFixed(2)} positions/s</div>
							<div><strong>推理平均批量:</strong> {status.evaluator_metrics ? (status.evaluator_metrics.average_batch_size || 0).toFixed(2) : '-'}</div>
							<div><strong>和棋原因:</strong> <code>{JSON.stringify(status.draw_causes || {})}</code></div>
							<div><strong>最近损失:</strong> {status.last_train_loss.toFixed(4)}</div>
							<div><strong>当前模型:</strong> <code>{status.current_model}</code></div>
							<div><strong>计算设备:</strong> <code>{status.active_device || status.requested_device || '-'}</code> {status.device_name || ''}</div>
							<div><strong>候选模型:</strong> <code>{status.candidate_model || '-'}</code></div>
							<div><strong>候选得分:</strong> {status.candidate_score == null ? '-' : status.candidate_score.toFixed(3)}</div>
							<div><strong>最近晋级:</strong> {status.promoted == null ? '-' : (status.promoted ? '是' : '否')}</div>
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
					<li><strong>训练流程：</strong>冠军模型自对弈 → Replay 训练候选 → 换边竞技评估 → 达标后晋级</li>
					<li><strong>JSONL 文件：</strong>保存在 data/ 目录，格式为 sp_YYYYMMDD_HHMMSS.jsonl，便于追溯和重用</li>
					<li><strong>Bootstrap：</strong>没有冠军模型时首轮使用基线 MCTS，首个成功候选自动成为冠军</li>
					<li><strong>候选保护：</strong>候选未达到晋级阈值时不会覆盖当前冠军；评测局数设为 0 可关闭门控</li>
					<li><strong>小批量训练：</strong>每批 10 局 × 3 轮训练，快速迭代，随时可停止</li>
					<li><strong>自动更新：</strong>页面每 2 秒刷新一次状态</li>
				</ul>
			</div>
		</div>
	);
}

ReactDOM.createRoot(document.getElementById('root')).render(<TrainControl />);

