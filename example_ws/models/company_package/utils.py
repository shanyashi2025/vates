import json
import numpy as np
import pandas as pd
import sys
from collections import defaultdict
from collections.abc import Iterable
from typing import Callable, Literal, overload


def run_with_json_config(func, config_path: str | None = None):
    """
    used for command `python {script.py} {config.json}`, JSON config file will be parsed by `sys.argv[1]`
    """
    if config_path is None:
        if len(sys.argv) < 2:
            raise SystemExit("Usage: python script.py config.json")
        config_path = sys.argv[1]

    with open(config_path, "r", encoding="utf-8") as file:
        kwargs = json.load(file)

    return func(**kwargs)


def load_file_df(read_func: Callable, filename_dict: dict[str, str], read_args: dict[str, dict] | None = None,
                 include: list[str] | None = None, exclude: list[str] | None = None) -> dict[str, pd.DataFrame]:
    if include and exclude:
        raise ValueError(f"Can specify either 'include' or 'exclude', but not both.")

    file_df_dict: dict = {}
    read_args = read_args or {}

    for key, name in filename_dict.items():
        if (include and key not in include) or (exclude and key in exclude):
            continue

        kwargs = read_args.get(key, {})
        if "missing_ok" in kwargs:
            missing_ok: bool = kwargs["missing_ok"]
            kwargs.pop("missing_ok")
        else:
            missing_ok = False
        df = read_func(name, default=pd.DataFrame(), **kwargs) if missing_ok else read_func(name, **kwargs)
        file_df_dict[key] = df.set_flags(allows_duplicate_labels=False)

    return file_df_dict


def parse_int_list_from_str(str_in: str, /, *, separator: str = ',', joiner: str = '-',
                            sort_list: Literal[None, 'ascending', 'asc', 'descending', 'desc'] = None,
                            on_duplicate: Literal['keep', 'remove', 'error'] = 'error') -> list[int]:
    """Parse string to a list of non-negative integers"""
    if not isinstance(str_in, str):
        raise TypeError(f"{str_in}: type {type(str_in)} is not allowed, expected 'str'.")

    import re
    int_lst = []
    parts = str_in.replace(' ', '').split(separator)

    for part in parts:
        if not part:
            pass
        elif re.fullmatch(rf'\d+\s*{joiner}\s*\d+', part):  # range like "1-5"
            s1, s2 = re.split(rf'\s*{joiner}\s*', part)
            n1, n2 = int(s1), int(s2)
            n1, n2 = min(n1, n2), max(n1, n2)
            int_lst.extend(range(n1, n2 + 1))
        elif re.fullmatch(r'\d+', part):  # single integer
            n = int(part)
            int_lst.append(n)
        else:
            raise ValueError(f"{part} is not allowed, expected non-negative integer, separated by '{separator}' "
                             f"and/or a range joined by '{joiner}'.")

    if sort_list is None:
        pass
    elif sort_list.lower() in ('ascending', 'asc'):
        int_lst.sort()
    elif sort_list.lower() in ('descending', 'desc'):
        int_lst.sort(reverse=True)

    int_set = set(int_lst)
    if len(int_lst) != len(int_set):
        on_duplicate = on_duplicate.lower()
        if on_duplicate == 'keep':
            pass
        elif on_duplicate == 'remove':
            int_lst = list(int_set)
        elif on_duplicate == 'error':
            dup_lst = [x for x in int_set if int_lst.count(x) > 1]
            raise ValueError(f"Duplicate entries in '{str_in}': e.g. {dup_lst[:min(5, len(dup_lst))]}. "
                             f"Revise the input, or specify duplicate_handler='keep' or 'remove'.")

    return int_lst


def _require_attr(objs: Iterable, attr_name: str | list[str] | tuple[str, ...]) -> None:
    attr_name = attr_name if isinstance(attr_name, list) else [attr_name]
    for name in attr_name:
        for obj in objs:
            if not hasattr(obj, name):
                raise AttributeError(f"'{type(obj).__name__}' has no attribute '{name}'.")

@overload
def sum_attr(objs: Iterable, *, attr_name: str, on_missing_attr: Literal["zerofill", "raise"] = "raise") -> float: ...

@overload
def sum_attr(objs: Iterable, *, attr_name: list[str] | tuple[str, ...],
             on_missing_attr: Literal["zerofill", "raise"] = "raise"
             ) -> np.ndarray: ...

@overload
def sum_attr(objs: Iterable, *, attr_name: str | list[str] | tuple[str, ...],
             on_missing_attr: Literal["zerofill", "raise"] = "raise"
             ) -> float | np.ndarray: ...

def sum_attr(objs: Iterable, *, attr_name: str | list[str] | tuple[str, ...],
             on_missing_attr: Literal["zerofill", "raise"] = "raise"
             ) -> float | np.ndarray:
    if not isinstance(attr_name, (str, list, tuple)):
        raise TypeError(f"Invalid type of name {type(attr_name)}, expected 'str' or 'list[str]'.")
    if on_missing_attr == "raise":
        _require_attr(objs, attr_name)
    if isinstance(attr_name, str):
        return sum(getattr(obj, attr_name, 0.0) for obj in objs)
    else: # isinstance(attr_name, list)
        n_name: int = len(attr_name)
        total: list[float] = [0.0] * n_name
        for i in range(n_name):
            total[i] = sum(getattr(obj, attr_name[i], 0.0) for obj in objs)
        return np.array(total, dtype=float)


@overload
def sum_attr_by_group(objs: Iterable, *, attr_name: str, group_by: str,
                      group_keys: str | list[str] | tuple[str, ...] | None = None,
                      on_missing_attr: Literal["zerofill", "raise"] = "raise") -> dict[str, float]: ...

@overload
def sum_attr_by_group(objs: Iterable, *, attr_name: list[str] | tuple[str, ...], group_by: str,
                      group_keys: str | list[str] | tuple[str, ...] | None = None,
                      on_missing_attr: Literal["zerofill", "raise"] = "raise") -> dict[str, np.ndarray]: ...

@overload
def sum_attr_by_group(objs: Iterable, *, attr_name: str | list[str] | tuple[str, ...], group_by: str,
                      group_keys: str | list[str] | tuple[str, ...] | None = None,
                      on_missing_attr: Literal["zerofill", "raise"] = "raise", ) -> dict[str, float | np.ndarray]: ...

def sum_attr_by_group(objs: Iterable, *, attr_name: str | list[str] | tuple[str, ...], group_by: str,
                      group_keys: str | list[str] | tuple[str, ...] | None = None,
                      on_missing_attr: Literal["zerofill", "raise"] = "raise", ) -> dict[str, float | np.ndarray]:
    """
    Returns:
        dict[str, float]: if type of `attr_name` is str
        dict[str, np.ndarray]: if type of `attr_name` is list[str]
    """
    if not isinstance(group_by, str):
        raise TypeError(f"Invalid type of 'group_by': {type(group_by)}, expected 'str'.")
    if not isinstance(attr_name, (str, list, tuple)):
        raise TypeError(f"Invalid type of name {type(attr_name)}, expected 'str' or 'list[str]'.")
    if group_keys is None:
        filtered = objs
    elif isinstance(group_keys, str):
        filtered = [x for x in objs if getattr(x, group_by) == group_keys]
    elif isinstance(group_keys, list):
        filtered = [x for x in objs if getattr(x, group_by) in group_keys]
    else:
        raise TypeError(f"Invalid type of 'group_keys': {type(group_keys)}, expected 'str' or 'list[str]'.")

    if on_missing_attr == "raise":
        _require_attr(filtered, attr_name)

    if isinstance(attr_name, str):
        totals: defaultdict[str, float] = defaultdict(float)
        for obj in filtered:
            key = getattr(obj, group_by)
            val = getattr(obj, attr_name, 0.0)
            totals[key] += val
        return dict(totals)  # dict[str, float]
    else:  # isinstance(attr_name, list)
        n_name = len(attr_name)
        totals: defaultdict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_name))
        for obj in filtered:
            key = getattr(obj, group_by)
            for i, name in enumerate(attr_name):
                val = getattr(obj, name, 0.0)
                totals[key][i] += val
        return dict(totals)  # dict[str, np.ndarray]
