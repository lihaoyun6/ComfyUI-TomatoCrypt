# ComfyUI-TomatoCrypt  
ComfyUI expansion of the **[🍅Tomato Crypt](https://dfqtphx.netlify.app/)**  
**[[📃中文版](./README_zh.md)]** 

## Preview
![](./preview.png)

## Installation

#### Install the node:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lihaoyun6/ComfyUI-TomatoCrypt.git
python -m pip install -r ComfyUI-TomatoCrypt/requirements.txt
```

## Usage 
Use the <kbd>Tomato Crypt</kbd> node to encrypt or decrypt images.  

- **mode**: `encrypt` is encryption mode, and `decrypt` is decryption mode.  
- **version**: We recommend using `v3`, as it is resistant to scaling attacks.
- **password**: (Optional) You must enter the correct password to decode the image.

## Credits
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) @comfyanonymous
- [小番茄图片混淆](https://xfqtphx.netlify.app/) @xfqtphx
