# ComfyUI-TomatoCrypt  
**[🍅大番茄图片混淆](https://dfqtphx.netlify.app/)**的 ComfyUI 插件版本  
**[[📃English](./README.md)]**   

## 预览
![](./preview.png)

## 安装

#### 安装节点:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lihaoyun6/ComfyUI-TomatoCrypt.git
python -m pip install -r ComfyUI-TomatoCrypt/requirements.txt
```

## 使用方法 
使用<kbd>Tomato Crypt</kbd>节点来对图片进行加密或解密. 

- **mode**：`encrypt` 为加密模式，`decrypt` 为解密模式.  
- **version**：推荐使用 `v3`，此算法可抵御缩放攻击.  
- **password**：（可选）解密图片时必须输入正确的密码.  

## 致谢
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) @comfyanonymous
- [小番茄图片混淆](https://xfqtphx.netlify.app/) @xfqtphx
