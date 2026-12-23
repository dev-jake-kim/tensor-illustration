# tensor-illustration

PyTorch 텐서를 matplotlib 히트맵으로 그린다.

## 설치

다른 프로젝트에서 GitHub 주소로 바로 설치한다.

```bash
# pip
pip install git+https://github.com/dev-jake-kim/tensor-illustration.git

# uv (pyproject.toml이 있는 프로젝트)
uv add git+https://github.com/dev-jake-kim/tensor-illustration.git

# uv (가상환경에 바로 설치)
uv pip install git+https://github.com/dev-jake-kim/tensor-illustration.git

# conda (환경을 activate한 뒤 pip 사용)
conda install pip git
pip install git+https://github.com/dev-jake-kim/tensor-illustration.git
```

conda의 `environment.yml`에서는 다음처럼 적는다.

```yaml
dependencies:
  - pip
  - git
  - pip:
      - git+https://github.com/dev-jake-kim/tensor-illustration.git
```

비공개 저장소라서 설치하는 컴퓨터에 GitHub 인증이 필요하다. `gh auth login` 후 `gh auth setup-git`을 실행하면 된다.

## 사용

```python
import torch
from tensor_illustration import illust

illust(torch.randn(8, 8))                        # 2D: 히트맵 하나
illust(torch.arange(10))                         # 1D: 한 줄
illust(torch.randn(4, 16, 16))                   # 3D 이상: 격자
illust(torch.randn(8, 8), save_path="a.png", show=False)
```

| 인자 | 기본값 | 설명 |
|---|---|---|
| `title` | shape, dtype | 그림 제목 |
| `cmap` | 자동 | 음수·양수가 섞이면 `RdBu_r`, 아니면 `viridis` |
| `vmin`, `vmax` | 자동 | 색 범위 |
| `annotate` | 자동 | 칸에 숫자 표시 (100칸 이하면 표시) |
| `max_panels` | 16 | 3D 이상에서 그릴 최대 칸 수 |
| `show` | `True` | `plt.show()` 호출 여부 |
| `save_path` | `None` | 저장할 파일 경로 |

반환값은 `matplotlib.figure.Figure`다. 많이 그릴 때는 `plt.close(fig)`로 닫는다.
