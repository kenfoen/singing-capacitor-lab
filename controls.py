"""纯黑白按钮，保留 ttk 原生键盘、焦点与禁用行为。"""
import tkinter as tk
from tkinter import ttk


def surface(root, solid=False, thickness=1, disabled=False, ring=False):
    # 九宫格背景只拉伸中央，圆角在各种按钮宽度下都保持一致。
    n = 25
    def inside(x, y, inset):
        radius = 9
        dx = max(radius-x, x-(n-1-radius), 0)
        dy = max(radius-y, y-(n-1-radius), 0)
        return dx*dx + dy*dy <= (radius-inset)**2
    def pixel(x, y):
        if not inside(x, y, 1):
            return "white"
        if disabled:
            return "black" if not inside(x,y,2) and (x+y)%4 < 2 else "white"
        if ring and not inside(x,y,4):
            return "black" if not inside(x,y,2) else "white"
        return "black" if solid or not inside(x,y, (4 if ring else 1)+thickness) else "white"
    img = tk.PhotoImage(master=root, width=n, height=n)
    img.put(" ".join("{"+" ".join(pixel(x,y) for x in range(n))+"}" for y in range(n)))
    return img


def install_buttons(root, style):
    if hasattr(root, "_control_images"):
        return
    images = root._control_images = {}
    for name,primary in (("TButton",False),("Primary.TButton",True)):
        key = ("Primary" if primary else "Secondary") + ".surface"
        normal = surface(root, primary)
        focus = surface(root, primary, ring=True)
        hover = surface(root, not primary)
        pressed = surface(root, primary, 2, ring=True)
        disabled = surface(root, disabled=True)
        images[key] = (normal,focus,hover,pressed,disabled)
        style.element_create(key, "image", normal, ("disabled",disabled),
                             ("pressed",pressed), ("active",hover), ("focus",focus),
                             border=11, sticky="nsew")
        style.layout(name, [(key, {"sticky":"nsew", "children":[
            ("Button.padding", {"sticky":"nsew", "children":[
                ("Button.label", {"sticky":"nsew"})]})]})])
        fg = "white" if primary else "black"
        style.configure(name, anchor="center", padding=(6,1), width=0,
                        foreground=fg, font=("Microsoft YaHei UI",10,"bold"))
        style.map(name, foreground=[("disabled","black"),("pressed",fg),
                                   ("active","black" if primary else "white"),("!disabled",fg)],
                  padding=[("pressed",(6,2,6,0))])
    root.option_add("*TCombobox.cursor","hand2")
    root.option_add("*TEntry.cursor","xterm")
    style.layout("Treeview.Heading", [
        ("Treeheading.padding", {"sticky":"nsew", "children":[
            ("Treeheading.text", {"sticky":"nsew"})]})])
    style.configure("Treeview.Heading", font=("Microsoft YaHei UI",10,"bold"),
                    padding=(2,7), background="white", foreground="black")


# 图标由 16 像素网格上的线段组成，尾部留出与文字的间距。
PATHS = {
    "模型验证": [[(1,1),(1,14),(15,14)],[(4,10),(7,6),(10,8),(15,2)]],
    "实验记录": [[(2,1),(14,1),(14,15),(2,15),(2,1)],[(5,5),(11,5)],[(5,8),(11,8)],[(5,11),(9,11)]],
    "导入 WAV": [[(1,10),(1,14),(15,14),(15,10)],[(8,1),(8,10)],[(4,6),(8,10),(12,6)]],
    "移除": [[(3,3),(13,13)],[(3,13),(13,3)]],
    "保存本组": [[(1,1),(11,1),(15,5),(15,15),(1,15),(1,1)],[(5,1),(5,6),(11,6),(11,1)],[(4,15),(4,10),(12,10),(12,15)]],
    "核对参数": [[(1,8),(6,13),(15,3)]],
    "复制本组": [[(5,5),(15,5),(15,15),(5,15),(5,5)],[(2,11),(1,11),(1,1),(11,1),(11,2)]],
    "清空": [[(1,4),(15,4)],[(6,1),(10,1)],[(3,4),(4,15),(12,15),(13,4)],[(6,7),(6,12)],[(10,7),(10,12)]],
    "锁": [[(2,7),(14,7),(14,15),(2,15),(2,7)],[(4,7),(4,4),(6,1),(10,1),(12,4),(12,7)],[(8,10),(8,12)]],
}
PATHS["删除"] = PATHS["清空"]
PATHS["导出当前列表"] = PATHS["导入 WAV"]
PATHS["列表回归"] = PATHS["模型验证"]
PATHS["编辑"] = [[(1,15),(2,11),(12,1),(15,4),(5,14),(1,15)],[(10,3),(13,6)]]


def icon(root, name, color):
    cache = root._control_images
    key = name, color
    if key not in cache:
        img = tk.PhotoImage(master=root,width=23,height=17)
        for path in PATHS[name]:
            for (x,y),(u,v) in zip(path,path[1:]):
                steps = max(abs(u-x),abs(v-y))
                for i in range(steps+1):
                    a,b = round(x+(u-x)*i/steps),round(y+(v-y)*i/steps)
                    img.put(color,to=(a,b,a+2,b+2))
        cache[key] = img
    return cache[key]


class Action(ttk.Button):
    def __init__(self, parent, **kwargs):
        root = parent._root()
        name = kwargs.get("text")
        if hasattr(root, "_control_images") and name in PATHS:
            primary = kwargs.get("style") == "Primary.TButton"
            normal = icon(root,name,"white" if primary else "black")
            hover = icon(root,name,"black" if primary else "white")
            off = icon(root,"锁","black")
            kwargs.update(image=(normal, "disabled",off, "pressed",normal, "active",hover),
                          compound="left")
        super().__init__(parent, **kwargs)
        self.bind("<Enter>", self._pointer, add=True)
        self.bind("<Motion>", self._pointer, add=True)

    def _pointer(self, event):
        cursor = "arrow" if self.instate(["disabled"]) else "hand2"
        if str(self["cursor"]) != cursor:
            self.configure(cursor=cursor)
