# Сборка SilmAI.exe: pyinstaller silm.spec --noconfirm
# Один файл, без консоли; интерфейс и исходные правила едут внутри exe.
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ver = re.search(r'__version__ = "([^"]+)"', Path("silm/__init__.py").read_text(encoding="utf-8")).group(1)
nums = tuple(int(x) for x in ver.split(".")) + (0,) * (4 - len(ver.split(".")))

datas = [("static", "static"), ("prompts", "prompts")]
binaries = []
# WebView2 и .NET-мост: DLL лежат внутри пакетов, pywebview и pythonnet ищут их рядом с собой
for pkg in ("webview", "pythonnet", "clr_loader"):
    datas += collect_data_files(pkg)
    binaries += collect_dynamic_libs(pkg)

version_info = None
try:
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                     VarFileInfo, VarStruct, VSVersionInfo)
    version_info = VSVersionInfo(
        ffi=FixedFileInfo(filevers=nums, prodvers=nums, mask=0x3F, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0,
                          date=(0, 0)),
        kids=[StringFileInfo([StringTable("040904B0", [
            StringStruct("CompanyName", "Andrii"),
            StringStruct("FileDescription", "SilmAI — личный ИИ-дизайнер"),
            StringStruct("FileVersion", ver),
            StringStruct("InternalName", "SilmAI"),
            StringStruct("OriginalFilename", "SilmAI.exe"),
            StringStruct("ProductName", "SilmAI"),
            StringStruct("ProductVersion", ver)])]),
            VarFileInfo([VarStruct("Translation", [1033, 1200])])])
except ImportError:
    pass

a = Analysis(
    ["run.py"],
    datas=datas,
    binaries=binaries,
    hiddenimports=["webview.platforms.winforms", "webview.platforms.edgechromium", "clr"],
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "gi", "cefpython3", "sympy", "matplotlib", "scipy"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="SilmAI",
    icon="assets/silm.ico",
    console=False,
    upx=False,
    version=version_info,
)
