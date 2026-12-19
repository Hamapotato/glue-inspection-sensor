"""海康 USB3 相机采集桥，向 WPF 输出 GLUE 内存帧协议。

模式：
  - software-once：软件触发一次并输出一帧；
  - continuous：关闭触发，连续输出；
  - external：等待 Line2 外部触发，收到一帧输出一帧；
  - enumerate：只枚举设备。

stdout 只包含 ``GLUE | width:u32 | height:u32 | length:u32 | Mono8``；
SDK 和触发日志全部写到 stderr。
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import time
from pathlib import Path


def _windows_sdk_candidates() -> list[Path]:
    """从 MVS 卸载登记项和常见目录定位 Python MvImport。"""

    candidates: list[Path] = []
    if os.name != "nt":
        return candidates
    try:
        import winreg

        roots = (
            r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
        )
        for root in roots:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as key:
                for index in range(winreg.QueryInfoKey(key)[0]):
                    try:
                        name = winreg.EnumKey(key, index)
                        with winreg.OpenKey(key, name) as item:
                            display = str(
                                winreg.QueryValueEx(item, "DisplayName")[0]
                            )
                            if "MVS" not in display.upper():
                                continue
                            uninstall = str(
                                winreg.QueryValueEx(item, "UninstallString")[0]
                            )
                        install_root = Path(uninstall).parent
                        candidates.append(
                            install_root
                            / "Development"
                            / "Samples"
                            / "Python"
                            / "MvImport"
                        )
                    except OSError:
                        continue
    except ImportError:
        pass
    return candidates


def _sdk_candidates(explicit: str | None) -> list[Path]:
    values: list[str] = []
    if explicit:
        values.append(explicit)
    env_value = os.environ.get("MVS_PYTHON_PATH", "")
    if env_value:
        values.append(env_value)
    values.extend(
        [
            "/opt/MVS/Samples/aarch64/Python/MvImport",
            "/opt/MVS/Samples/64/Python/MvImport",
            "/opt/MVS/Samples/32/Python/MvImport",
            "/opt/MVS/Samples/Linux/Python/MvImport",
        ]
    )
    candidates = [Path(value) for value in values if value]
    candidates.extend(_windows_sdk_candidates())
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def load_mvimport(explicit: str | None):
    """加载 MVS Python 示例模块；找不到时给出可执行错误。"""

    for candidate in _sdk_candidates(explicit):
        if not (candidate / "MvCameraControl_class.py").is_file():
            continue
        sys.path.insert(0, str(candidate))
        try:
            import MvCameraControl_class as mv

            print(f"[mvs] 使用 SDK 路径：{candidate}", file=sys.stderr)
            return mv
        except (ImportError, OSError) as exc:
            print(
                f"[mvs] SDK 路径不可用：{candidate} · {exc}",
                file=sys.stderr,
            )
            sys.path.pop(0)
    raise SystemExit(
        "[mvs] 找不到 MvImport；请安装 MVS SDK，或设置 "
        "MVS_PYTHON_PATH / --sdk 指向含 MvCameraControl_class.py 的目录"
    )


def _require(cam, operation: str, key: str, result: int) -> None:
    """关键触发配置失败时立即终止，禁止带着不确定状态采集。"""

    if result != 0:
        raise RuntimeError(
            f"{operation}({key}) 失败，返回码 0x{result & 0xFFFFFFFF:08X}"
        )


def _decode_device_text(value) -> str:
    """解码 SDK 的固定长度字符数组，遇到 NUL 停止。"""

    raw = bytearray()
    for item in value:
        if int(item) == 0:
            break
        raw.append(int(item))
    return raw.decode("utf-8", errors="replace")


def _configure_trigger(cam, mode: str, edge: str) -> None:
    """按模式配置触发；失败参数会直接终止采集。"""

    if mode == "continuous":
        _require(
            cam,
            "设置触发模式",
            "TriggerMode=Off",
            cam.MV_CC_SetEnumValue("TriggerMode", 0),
        )
        return

    _require(
        cam,
        "设置触发选择器",
        "TriggerSelector=FrameBurstStart",
        cam.MV_CC_SetEnumValueByString(
            "TriggerSelector",
            "FrameBurstStart",
        ),
    )
    _require(
        cam,
        "设置触发缓存",
        "TriggerCacheEnable=False",
        cam.MV_CC_SetBoolValue("TriggerCacheEnable", False),
    )
    _require(
        cam,
        "设置单次突发帧数",
        "AcquisitionBurstFrameCount=1",
        cam.MV_CC_SetIntValue("AcquisitionBurstFrameCount", 1),
    )
    if mode == "software-once":
        _require(
            cam,
            "设置软件触发源",
            "TriggerSource=Software",
            cam.MV_CC_SetEnumValueByString(
                "TriggerSource",
                "Software",
            ),
        )
    else:
        _require(
            cam,
            "设置线路选择",
            "LineSelector=Line2",
            cam.MV_CC_SetEnumValueByString(
                "LineSelector",
                "Line2",
            ),
        )
        _require(
            cam,
            "设置线路方向",
            "LineMode=Input",
            cam.MV_CC_SetEnumValueByString("LineMode", "Input"),
        )
        _require(
            cam,
            "设置外部触发源",
            "TriggerSource=Line2",
            cam.MV_CC_SetEnumValueByString(
                "TriggerSource",
                "Line2",
            ),
        )
        _require(
            cam,
            "设置外部触发边沿",
            f"TriggerActivation={edge}",
            cam.MV_CC_SetEnumValueByString(
                "TriggerActivation",
                edge,
            ),
        )
    _require(
        cam,
        "设置触发延迟",
        "TriggerDelay=0",
        cam.MV_CC_SetFloatValue("TriggerDelay", 0.0),
    )
    _require(
        cam,
        "启用触发模式",
        "TriggerMode=On",
        cam.MV_CC_SetEnumValue("TriggerMode", 1),
    )


def _configure_image(cam, mv, exposure_us: float | None, gain_db: float | None):
    """关闭自动曝光/增益，统一输出 Mono8。"""

    cam.MV_CC_SetEnumValue("ExposureAuto", 0)
    if exposure_us is not None:
        cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_us))
    cam.MV_CC_SetEnumValue("GainAuto", 0)
    if gain_db is not None:
        cam.MV_CC_SetFloatValue("Gain", float(gain_db))
    cam.MV_CC_SetEnumValue(
        "PixelFormat",
        mv.PixelType_Gvsp_Mono8,
    )
    exposure = mv.MVCC_FLOATVALUE()
    if cam.MV_CC_GetFloatValue("ExposureTime", exposure) == 0:
        print(
            f"[mvs] ExposureTime={exposure.fCurValue:.0f} us",
            file=sys.stderr,
        )
    gain = mv.MVCC_FLOATVALUE()
    if cam.MV_CC_GetFloatValue("Gain", gain) == 0:
        print(
            f"[mvs] Gain={gain.fCurValue:.2f} dB",
            file=sys.stderr,
        )


def _decode_frame(cam, mv, payload, frame_info, cast, pointer, c_ubyte) -> bytes:
    """把 SDK 帧转换为连续的 Mono8 字节。"""

    width = int(frame_info.nWidth)
    height = int(frame_info.nHeight)
    if frame_info.enPixelType == mv.PixelType_Gvsp_Mono8:
        data = bytes(payload[: int(frame_info.nFrameLen)])
    else:
        destination = (c_ubyte * (width * height))()
        convert = mv.MV_CC_PIXEL_CONVERT_PARAM()
        convert.nWidth = width
        convert.nHeight = height
        convert.enSrcPixelType = frame_info.enPixelType
        convert.pSrcData = cast(payload, pointer(c_ubyte))
        convert.nSrcDataLen = int(frame_info.nFrameLen)
        convert.enDstPixelType = mv.PixelType_Gvsp_Mono8
        convert.pDstBuffer = destination
        convert.nDstBufferSize = width * height
        result = cam.MV_CC_ConvertPixelType(convert)
        if result != 0:
            raise RuntimeError(
                f"像素格式转换失败，返回码 0x{result & 0xFFFFFFFF:08X}"
            )
        data = bytes(destination)
    if len(data) != width * height:
        raise RuntimeError(
            f"Mono8 帧长度异常：{len(data)} != {width} * {height}"
        )
    return data


def main() -> int:
    parser = argparse.ArgumentParser(
        description="海康 USB3 相机采集并输出 GLUE 内存帧"
    )
    parser.add_argument(
        "--mode",
        choices=("enumerate", "software-once", "continuous", "external"),
        default="enumerate",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--exposure-us", type=float, default=None)
    parser.add_argument("--gain-db", type=float, default=None)
    parser.add_argument(
        "--edge",
        choices=("RisingEdge", "FallingEdge"),
        default="RisingEdge",
    )
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--sdk", default=None)
    args = parser.parse_args()

    mv = load_mvimport(args.sdk)
    from ctypes import POINTER, cast, c_ubyte

    device_list = mv.MV_CC_DEVICE_INFO_LIST()
    result = mv.MvCamera.MV_CC_EnumDevices(
        mv.MV_USB_DEVICE,
        device_list,
    )
    if result != 0:
        print(
            f"[mvs] 枚举失败，返回码 0x{result & 0xFFFFFFFF:08X}",
            file=sys.stderr,
        )
        return 2
    count = int(device_list.nDeviceNum)
    print(f"[mvs] 发现 {count} 台 USB3 Vision 相机", file=sys.stderr)
    for index in range(count):
        device = cast(
            device_list.pDeviceInfo[index],
            POINTER(mv.MV_CC_DEVICE_INFO),
        ).contents
        usb = device.SpecialInfo.stUsb3VInfo
        print(
            f"[mvs] [{index}] {_decode_device_text(usb.chModelName)} "
            f"序列号 {_decode_device_text(usb.chSerialNumber)}",
            file=sys.stderr,
        )
    if args.mode == "enumerate":
        return 0 if count else 3
    if count == 0:
        print(
            "[mvs] 未发现相机；检查 USB3 口、线缆以及 MVS 客户端是否占用设备",
            file=sys.stderr,
        )
        return 3
    if args.device < 0 or args.device >= count:
        print(
            f"[mvs] --device {args.device} 越界（共 {count} 台）",
            file=sys.stderr,
        )
        return 3

    info = cast(
        device_list.pDeviceInfo[args.device],
        POINTER(mv.MV_CC_DEVICE_INFO),
    ).contents
    cam = mv.MvCamera()
    opened = False
    grabbing = False
    try:
        result = cam.MV_CC_CreateHandle(info)
        _require(cam, "创建句柄", "CreateHandle", result)
        result = cam.MV_CC_OpenDevice(mv.MV_ACCESS_Exclusive, 0)
        _require(cam, "打开设备", "OpenDevice", result)
        opened = True
        _configure_image(cam, mv, args.exposure_us, args.gain_db)
        _configure_trigger(cam, args.mode, args.edge)

        payload_meta = mv.MVCC_INTVALUE()
        result = cam.MV_CC_GetIntValue("PayloadSize", payload_meta)
        _require(cam, "读取帧容量", "PayloadSize", result)
        payload = (c_ubyte * int(payload_meta.nCurValue))()
        result = cam.MV_CC_StartGrabbing()
        _require(cam, "开始取流", "StartGrabbing", result)
        grabbing = True

        if args.mode == "software-once":
            time.sleep(0.05)
            result = cam.MV_CC_SetCommandValue("TriggerSoftware")
            _require(cam, "发送软件触发", "TriggerSoftware", result)
            print(
                "[mvs] 已发送软件触发，等待单帧接收",
                file=sys.stderr,
            )
        elif args.mode == "external":
            print(
                f"[mvs] 等待 Line2/{args.edge} 外部触发；程序不发送软件触发",
                file=sys.stderr,
            )
        else:
            print(
                "[mvs] TriggerMode=Off，连续取流",
                file=sys.stderr,
            )

        frame_info = mv.MV_FRAME_OUT_INFO_EX()
        output = sys.stdout.buffer
        sequence = 0
        limit = 1 if args.mode == "software-once" else args.frames
        period = 1.0 / args.fps if args.fps > 0 else 0.0
        waiting_logged = False
        while limit <= 0 or sequence < limit:
            started = time.perf_counter()
            result = cam.MV_CC_GetOneFrameTimeout(
                payload,
                int(payload_meta.nCurValue),
                frame_info,
                2000,
            )
            if result != 0:
                if args.mode == "external":
                    if not waiting_logged:
                        print(
                            "[mvs] 当前没有外部触发帧，继续等待",
                            file=sys.stderr,
                        )
                        waiting_logged = True
                    continue
                print(
                    "[mvs] 取帧超时或失败，返回码 "
                    f"0x{result & 0xFFFFFFFF:08X}",
                    file=sys.stderr,
                )
                break
            waiting_logged = False
            width = int(frame_info.nWidth)
            height = int(frame_info.nHeight)
            data = _decode_frame(
                cam,
                mv,
                payload,
                frame_info,
                cast,
                POINTER,
                c_ubyte,
            )
            output.write(
                b"GLUE"
                + struct.pack("<III", width, height, len(data))
                + data
            )
            output.flush()
            sequence += 1
            print(
                f"[mvs] 已输出第 {sequence} 帧：{width}x{height} Mono8",
                file=sys.stderr,
            )
            delay = period - (time.perf_counter() - started)
            if args.mode == "continuous" and delay > 0:
                time.sleep(delay)
        if args.mode == "software-once" and sequence != 1:
            raise RuntimeError("软件触发未在超时时间内返回恰好一帧")
        return 0
    except (BrokenPipeError, KeyboardInterrupt):
        return 0
    except (RuntimeError, OSError) as exc:
        print(f"[mvs] {exc}", file=sys.stderr)
        return 1
    finally:
        if grabbing:
            cam.MV_CC_StopGrabbing()
        if opened:
            cam.MV_CC_CloseDevice()
        cam.MV_CC_DestroyHandle()


if __name__ == "__main__":
    raise SystemExit(main())
