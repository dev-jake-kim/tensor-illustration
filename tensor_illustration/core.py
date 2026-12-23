import itertools
import math

import matplotlib.pyplot as plt
import torch


def illust(
    tensor,
    *,
    title=None,
    cmap=None,
    vmin=None,
    vmax=None,
    annotate=None,
    max_panels=16,
    show=True,
    save_path=None,
):
    """텐서를 히트맵으로 그리고 matplotlib Figure를 반환한다.

    0D, 1D 텐서는 한 줄짜리 히트맵, 2D는 히트맵 하나로 그린다.
    3D 이상은 마지막 두 차원을 히트맵으로 삼아 격자에 나눠 그리며,
    모든 칸이 같은 색 범위를 쓴다.

    Args:
        tensor: 시각화할 torch.Tensor. GPU 텐서나 grad가 있는 텐서도 된다.
        title: 그림 제목. 없으면 shape와 dtype을 적는다.
        cmap: matplotlib colormap 이름. 없으면 값에 음수와 양수가 섞였을 때
            "RdBu_r"(0이 가운데), 그 밖에는 "viridis"를 쓴다.
        vmin, vmax: 색 범위. 없으면 유한한 값의 최솟값과 최댓값.
        annotate: 칸마다 숫자를 적을지 여부. 없으면 칸이 100개 이하일 때 적는다.
        max_panels: 3D 이상에서 그릴 최대 칸 수.
        show: True면 plt.show()를 호출한다.
        save_path: 지정하면 그림을 이 경로에 저장한다.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"torch.Tensor가 필요합니다: {type(tensor).__name__}")
    if tensor.is_complex():
        raise TypeError("복소수 텐서는 지원하지 않습니다. .abs()나 .real을 넘기세요.")
    if tensor.numel() == 0:
        raise ValueError(f"빈 텐서는 그릴 수 없습니다: shape={tuple(tensor.shape)}")
    if max_panels < 1:
        raise ValueError("max_panels는 1 이상이어야 합니다.")

    data = tensor.detach()
    if data.is_sparse:
        data = data.to_dense()
    # bfloat16 등은 numpy로 바로 못 바꾸므로 float으로 변환한다.
    data = data.cpu().float()
    while data.dim() < 2:
        data = data.unsqueeze(0)

    finite = data[torch.isfinite(data)]
    low = finite.min().item() if finite.numel() else 0.0
    high = finite.max().item() if finite.numel() else 1.0
    if cmap is None:
        if low < 0 < high:
            cmap = "RdBu_r"
            bound = max(-low, high)
            low, high = -bound, bound
        else:
            cmap = "viridis"
    vmin = low if vmin is None else vmin
    vmax = high if vmax is None else vmax
    colormap = plt.get_cmap(cmap).with_extremes(bad="gray")  # NaN은 회색

    lead_shape = data.shape[:-2]
    total = math.prod(lead_shape)
    indices = list(
        itertools.islice(itertools.product(*map(range, lead_shape)), max_panels)
    )
    ncols = math.ceil(math.sqrt(len(indices)))
    nrows = math.ceil(len(indices) / ncols)

    height, width = data.shape[-2:]
    panel_w = min(max(width * 0.5, 3.0), 8.0)
    panel_h = min(max(height * 0.5, 1.5), 8.0)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_w * ncols + 1.0, panel_h * nrows + 0.8),
        squeeze=False,
        layout="constrained",
    )

    if annotate is None:
        annotate = height * width * len(indices) <= 100

    flat_axes = list(axes.flat)
    for ax, index in zip(flat_axes, indices):
        matrix = data[index].numpy()
        image = ax.imshow(
            matrix,
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            aspect="auto",
            interpolation="nearest",
        )
        if index:
            ax.set_title(f"[{', '.join(map(str, index))}, :, :]")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.yaxis.get_major_locator().set_params(integer=True)
        if tensor.dim() < 2:
            ax.set_yticks([])
        if annotate:
            _annotate(ax, image, matrix, tensor.is_floating_point())

    for ax in flat_axes[len(indices):]:
        ax.axis("off")

    fig.colorbar(image, ax=flat_axes)

    if title is None:
        dtype = str(tensor.dtype).removeprefix("torch.")
        title = f"shape={tuple(tensor.shape)}, dtype={dtype}"
        if total > len(indices):
            title += f" (showing {len(indices)} of {total})"
    fig.suptitle(title)

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def _annotate(ax, image, matrix, is_float):
    for (row, col), value in zip(
        itertools.product(*map(range, matrix.shape)), matrix.flat
    ):
        r, g, b, _ = image.cmap(image.norm(value))
        brightness = 0.299 * r + 0.587 * g + 0.114 * b
        ax.text(
            col,
            row,
            f"{value:.3g}" if is_float else f"{value:.0f}",
            ha="center",
            va="center",
            fontsize=8,
            color="black" if brightness > 0.5 else "white",
        )
