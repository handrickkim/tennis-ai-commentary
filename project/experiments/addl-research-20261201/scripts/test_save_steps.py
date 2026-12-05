"""--save-steps 훅 CPU 시험: 작은 모델로 (1) 지정 step 에서만 저장되는지 (2) 훅이 있어도 학습 결과(가중치·옵티마이저 상태)가 bit 단위로 같은지 확인."""
import json, sys, tempfile, types
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import run_scale  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.l = torch.nn.Linear(8, 3); self.drop = torch.nn.Dropout(0.1)
    def forward(self, x): return self.l(self.drop(x))
    def save_pretrained(self, d, safe_serialization=True):
        from safetensors.torch import save_file
        Path(d).mkdir(parents=True, exist_ok=True); save_file({k: v.detach().clone() for k, v in self.state_dict().items()}, str(Path(d) / 'adapter_model.safetensors'))


def train_loop(T, steps=7):
    torch.manual_seed(0); m = T.build_model(); opt = torch.optim.AdamW(m.parameters(), lr=1e-2); g = torch.Generator().manual_seed(1)
    for _ in range(steps):
        x = torch.randn(4, 8, generator=g); loss = m(x).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.clone() for k, v in m.state_dict().items()}, opt.state_dict()


orig = torch.optim.AdamW
T0 = types.SimpleNamespace(build_model=Tiny); w0, s0 = train_loop(T0)
with tempfile.TemporaryDirectory() as td:
    T1 = types.SimpleNamespace(build_model=Tiny); saved = run_scale.install_save_hook(T1, lambda: Path(td), {3, 5})
    w1, s1 = train_loop(T1)
    torch.optim.AdamW = orig
    ok_steps = [r['step'] for r in saved] == [3, 5] and all((Path(td) / f'adapters/step{n}/adapter_model.safetensors').exists() for n in (3, 5)) and not (Path(td) / 'adapters/step4').exists()
    same_w = all(torch.equal(w0[k], w1[k]) for k in w0)
    same_opt = all(torch.equal(a['exp_avg'], b['exp_avg']) and torch.equal(a['exp_avg_sq'], b['exp_avg_sq']) for a, b in zip(s0['state'].values(), s1['state'].values()))
    rec = json.loads((Path(td) / 'step_checkpoints.json').read_text())
print(json.dumps({'saves_only_at_requested_steps': ok_steps, 'weights_bitwise_equal_with_hook': same_w, 'optimizer_state_equal': same_opt, 'record': [r['step'] for r in rec]}))
sys.exit(0 if ok_steps and same_w and same_opt else 1)
