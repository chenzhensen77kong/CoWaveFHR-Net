# CoWaveFHR-Net 简洁版页面

页面和 README 仅保留项目标题、作者、网络结构图、信号示意图，以及简短的方法说明。没有实验指标、结果表格、实验对比图或图表交互。

## 本地预览

在项目根目录执行：

```powershell
python -m http.server 8000 --directory docs
```

浏览器打开 <http://localhost:8000>，或在本机浏览器直接打开 `docs/index.html`。页面无需 JavaScript、Node.js 或构建步骤。

## GitHub Pages

将上传包解压后，保留目录结构上传到目标仓库。在 **Settings → Pages** 中选择 **Deploy from a branch**，选择对应分支与 **`/docs`** 目录，保存。

部署后，将 README 中的 `docs/index.html` 链接替换为实际网址，显示文字改为 `Project page`。

[GitHub 官方发布源说明](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## 文件

- `README.md`：简洁版仓库首页。
- `docs/index.html`：项目展示网页。
- `docs/styles.css`：页面样式与手机适配。
- `docs/assets/architecture.jpg`：原论文网络结构图。
- `docs/assets/signal-overview.png`：原论文 FHR、基线和事件示意图。
- `docs/assets/CoWaveFHR-Net-paper.pdf`：完整论文，读者可通过 Paper 链接查阅。
- `docs/downloads/CoWaveFHR-Net.py`：模型代码下载。

上传包不含实验结果 CSV、预测对比图、临床数据或训练权重。原始研究代码未修改。完整论文保持原样，正文仍包含其原有实验内容。

当前未连接远程 GitHub 仓库，本次只更新本地文件和上传包。
