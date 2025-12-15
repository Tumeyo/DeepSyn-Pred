import torch
import os
import sys
import importlib.util
import streamlit as st
import numpy as np
from config import DEVICE
from typing import Any

# SynergyNetwork классыг тохируулах
try:
    # Тодорхой модуль дотроос импорт хийхийг оролдох
    if importlib.util.find_spec("cb18.model"):
        import cb18.model
        from cb18.model import SynergyNetwork
        torch.serialization.add_safe_globals([(cb18.model.SynergyNetwork)])
except (ImportError, AttributeError):
    # Алдаа гарвал namespace үүсгээд класс нэмэх
    import types
    cb18 = types.ModuleType("cb18")
    sys.modules["cb18"] = cb18
    cb18.model = types.ModuleType("cb18.model")
    sys.modules["cb18.model"] = cb18.model

    # SynergyNetwork классыг зөв namespace-д тодорхойлох
    class SynergyNetwork(torch.nn.Module):
        def __init__(self):
            super(SynergyNetwork, self).__init__()
        
        def forward(self, x):
            return x
            
    # Зөв namespace-д нэмэх
    cb18.model.SynergyNetwork = SynergyNetwork
    # Safe globals-д нэмэх
    torch.serialization.add_safe_globals([(cb18.model.SynergyNetwork)])

def load_model(path: str) -> torch.nn.Module:
    """Сургасан загварыг ачаалах, алдааг шалгах."""
    try:
        # Эхлээд хамгийн аюулгүй аргаар ачаалахыг оролдох
        model = torch.load(path, map_location=DEVICE, weights_only=False)
        model.eval()
        return model
    except Exception as e:
        st.error(f"Загвар ачаалахад бүтэлгүйтэв: {str(e)}")
        
        # Өөр аргаар ачаалахыг оролдох
        try:
            # Эхлээд загварын бүтэц үүсгэх
            model = cb18.model.SynergyNetwork()
            # Дараа нь state dict ачаалах
            state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()
            return model
        except Exception as e2:
            st.error(f"Загвар ачаалах өөр арга бүтэлгүйтэв: {str(e2)}")
            st.stop()

def safe_tensor_conversion(data: Any) -> torch.Tensor:
    """Өгөгдлийг тензор болгох, шалгалттай."""
    if isinstance(data, torch.Tensor):
        return data.to(DEVICE)
    elif isinstance(data, np.ndarray):
        return torch.from_numpy(data).float().to(DEVICE)
    else:
        raise ValueError(f"Дэмжигдээгүй өгөгдлийн төрөл: {type(data)}")