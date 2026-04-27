"""
config_loader.py
Loads pipeline configuration from an INI file using ConfigParser.

Usage:
    from config_loader import load_config, get_section
    cfg = load_config("config.ini")
"""

import configparser
import os


def load_config(path="config.ini"):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    cfg = configparser.ConfigParser()
    cfg.read(path)
    return cfg


def get_float_tuple(cfg, section, key):
    raw = cfg.get(section, key)
    return tuple(float(x.strip()) for x in raw.split(","))


def get_float(cfg, section, key, fallback=0.0):
    return cfg.getfloat(section, key, fallback=fallback)


def get_int(cfg, section, key, fallback=0):
    return cfg.getint(section, key, fallback=fallback)


def get_bool(cfg, section, key, fallback=False):
    return cfg.getboolean(section, key, fallback=fallback)


def get_str(cfg, section, key, fallback=""):
    return cfg.get(section, key, fallback=fallback)


def get_list(cfg, section, key):
    raw = cfg.get(section, key)
    return [x.strip() for x in raw.split(",")]


def get_section_dict(cfg, section):
    if not cfg.has_section(section):
        return {}
    return dict(cfg.items(section))


def config_summary(cfg):
    summary = {}
    for sec in cfg.sections():
        summary[sec] = dict(cfg.items(sec))
    return summary
