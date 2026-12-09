"""Logging and metadata functions for documenting analysis operations.

Provides utilities for capturing function arguments, recording timestamps,
and adding configuration metadata to data arrays for reproducibility.
"""
import inspect
import json
import functools
import sys
from datetime import datetime
import papylio
import numpy as np
import copy

def function_arguments(function, function_locals):
    """Extract function arguments from local variables.

    Parameters
    ----------
    function : callable
        Function whose arguments to extract
    function_locals : dict
        Local variables dictionary (typically from locals())

    Returns
    -------
    dict
        Dictionary of parameter names to values
    """
    signature = inspect.signature(function)
    filtered_locals = {key: value for key, value in function_locals.items() if key in signature.parameters}
    bound_args = signature.bind_partial(**filtered_locals)
    bound_args.apply_defaults()
    all_argument_values = bound_args.arguments
    all_argument_values.pop('self', None)
    all_argument_values = copy.deepcopy(all_argument_values)

    if list(all_argument_values.keys())==['configuration']:
        all_argument_values = all_argument_values['configuration']

    return all_argument_values

def function_arguments_to_json(function, function_locals):
    """Serialize function arguments to JSON string.

    Parameters
    ----------
    function : callable
        Function whose arguments to serialize
    function_locals : dict
        Local variables dictionary (typically from locals())

    Returns
    -------
    str
        JSON-serialized function arguments
    """
    arguments = function_arguments(function, function_locals)
    arguments_json = arguments_to_json(arguments)
    return arguments_json

def arguments_to_json(arguments):
    for keyword, argument in arguments.items():
        if isinstance(arguments[keyword], (slice, range)):
            arguments[keyword] = str(argument)
        elif isinstance(arguments[keyword], np.ndarray):
            arguments[keyword] = arguments[keyword].tolist()
        elif isinstance(arguments[keyword], dict):
            arguments[keyword] = arguments_to_json(arguments[keyword])
    return json.dumps(arguments)

def arguments_from_json(arguments):
    if isinstance(arguments, str):
        arguments = json.loads(arguments)

    for keyword, argument in arguments.items():
        if isinstance(argument, str):
            if argument.startswith('{') and argument.endswith('}'):
                arguments[keyword] = arguments_from_json(argument)
            elif argument.startswith('slice('):
                values = argument[6:-1].split(',')
                arguments[keyword] = slice(*[
                    int(n.strip()) if n.strip() != 'None' else None
                    for n in values
                ])
            elif argument.startswith('range('):
                values = [int(n.strip()) for n in argument[6:-1].split(',')]
                arguments[keyword] = range(*values)



    return arguments


def get_current_datetime():
    """Get current date and time as formatted string.

    Returns
    -------
    str
        Current datetime in format 'YYYY-MM-DD HH:MM:SS'
    """
    current_datetime = datetime.now()
    return current_datetime.strftime("%Y-%m-%d %H:%M:%S")

def add_configuration_to_dataarray(dataarray, function=None, function_locals=None, units=None):
    """Add metadata and configuration to a data array.

    Adds version, timestamp, and optionally function arguments and units
    to the data array's attributes for documentation and reproducibility.

    Parameters
    ----------
    dataarray : xr.DataArray
        Data array to annotate
    function : callable, optional
        Function that generated the data (default: None)
    function_locals : dict, optional
        Local variables from the generating function (default: None)
    units : str, optional
        Unit of measurement for the data (default: None)

    Returns
    -------
    xr.DataArray
        Data array with added metadata
    """
    dataarray.attrs['version'] = papylio.__version__
    if function is not None:
        dataarray.attrs['configuration'] = function_arguments_to_json(function, function_locals)
    dataarray.attrs['datetime'] = get_current_datetime()
    if units is not None:
        dataarray.attrs['units'] = units
    return dataarray

# def log_call(method):
#     """Decorator that logs a method call with its arguments using self.logger."""
#     @functools.wraps(method)
#     def wrapper(self, *args, **kwargs):
#         if hasattr(self, "logger"):
#             # Format args/kwargs into a readable string
#             sig = inspect.signature(method)
#             bound = sig.bind(self, *args, **kwargs)
#             bound.apply_defaults()
#             # Drop `self` for clarity
#             call_args = ", ".join(f"{k}={v!r}" for k, v in list(bound.arguments.items())[1:])
#             self.logger.info(f"Called {method.__name__}({call_args})")
#         return method(self, *args, **kwargs)
#     return wrapper
#
# def log_call(method):
#     """Log only if the method was called from outside the class."""
#     @functools.wraps(method)
#     def wrapper(self, *args, **kwargs):
#         # Get the call stack
#         stack = inspect.stack()
#
#         # Caller is the frame one level above this decorator
#         # We'll look a few levels up to find the first non-File caller
#         called_from_inside = False
#         for frame_info in stack[1:]:
#             caller_locals = frame_info.frame.f_locals
#             # If 'self' exists and is the same instance, it's an internal call
#             if caller_locals.get("self") is self:
#                 called_from_inside = True
#                 break
#
#         # Log only if called externally
#         if not called_from_inside and hasattr(self, "logger"):
#             arg_str = ", ".join(
#                 [f"{k}={v!r}" for k, v in {**dict(zip(method.__code__.co_varnames[1:], args)), **kwargs}.items()]
#             )
#             self.logger.info(f"Called {method.__name__}({arg_str})")
#
#         return method(self, *args, **kwargs)
#     return wrapper

def log_call(method):
    """Log external calls first, then log exceptions if they occur."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        # Early exit if logging disabled
        if not getattr(self, 'perform_logging', False):
            return method(self, *args, **kwargs)

        # # Determine if this is an external call
        # stack = inspect.stack()
        # called_from_inside = any(frame.frame.f_locals.get("self") is self for frame in stack[1:])
        # Only inspect stack if logging is enabled
        caller = sys._getframe(1).f_locals.get("self")
        called_from_inside = caller is self

        # Prepare argument string
        arg_str = ", ".join(
            f"{k}={v!r}" for k, v in {**dict(zip(method.__code__.co_varnames[1:], args)), **kwargs}.items()
        )

        # 1️⃣ Log method call first if external
        if not called_from_inside and hasattr(self, "_logger"):
            self._log('info', f"Called {method.__name__}({arg_str})")

        # 2️⃣ Execute the method and catch exceptions
        try:
            return method(self, *args, **kwargs)
        except Exception:
            if hasattr(self, "_logger"):
                self._log('exception', f"Exception in {method.__name__}({arg_str})")
            raise  # re-raise after logging
    return wrapper

# import time
# def log_call(method):
#     @functools.wraps(method)
#     def wrapper(self, *args, **kwargs):
#         start = time.time()
#         result = method(self, *args, **kwargs)
#         elapsed = time.time() - start
#         if hasattr(self, "logger"):
#             self.logger.info(f"{method.__name__} executed in {elapsed:.3f}s")
#         return result
#     return wrapper

#
# def log_all_methods(cls):
#     """Class decorator that applies @log_call to all public methods."""
#     for name, method in cls.__dict__.items():
#         if callable(method) and not name.startswith("_"):
#             setattr(cls, name, log_call(method))
#     return cls

def log_all_methods(cls):
    """Decorates all public methods and property setters/getters of a class."""
    for name, attr in cls.__dict__.items():
        if name.startswith("_"):
            continue  # skip private

        # Regular callable method
        if callable(attr):
            setattr(cls, name, log_call(attr))

        # Property
        elif isinstance(attr, property):
            fs = []
            for x in ['fget', 'fset', 'fdel']:
                f = getattr(attr, x)
                if f:
                    f.__name__ = name  # Otherwise it would print "wrapper()" due to the return_none_when_executed_by_pycharm decorator
                    if x == 'fget':
                        fs.append(f)
                    else:
                        fs.append(log_call(f))
                else:
                    fs.append(None)

            setattr(cls, name, property(*fs, attr.__doc__))
            # # Wrap getter
            # fget = log_call(attr.fget) if attr.fget else None
            # # Wrap setter
            # fset = log_call(attr.fset) if attr.fset else None
            # # Wrap deleter
            # fdel = log_call(attr.fdel) if attr.fdel else None
            # # Replace property with wrapped one
            # setattr(cls, name, property(fget, fset, fdel, attr.__doc__))

    return cls