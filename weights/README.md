# 网络权重 / Network weights

两个深度学习网络的权重文件不在仓库中（每个约 82 MB）：

| 文件 | 网络 |
|---|---|
| `single_frame.pt` | 单帧网络（每帧估计一次，取全部帧的中位数） |
| `joint200.pt` | 200 帧网络（对 200 帧的特征取平均后回归） |

需要时请联系作者获取，下载后放在本文件夹（`weights/`）中，文件名保持不变。

只用经典配对和 GMM 时不需要这两个文件，运行时用 `--methods pairs,gmm`，或在图形界面中不勾选网络方法。

The weights of the two networks (`single_frame.pt`, `joint200.pt`, about 82 MB each) are not included. Put them in this folder to run the network methods; classic pairing and GMM do not need them.
