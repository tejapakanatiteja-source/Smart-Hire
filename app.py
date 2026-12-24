"""Compatibility entrypoint that delegates to app/streamlit_app.py."""

import importlib.util  # Import module-loading utilities for dynamic file execution.
from pathlib import Path  # Import Path for OS-independent path resolution.

_APP_PATH = Path(__file__).resolve().parent / "app" / "streamlit_app.py"  # Compute absolute path to the main Streamlit app module.
_SPEC = importlib.util.spec_from_file_location("smarthire_streamlit_app", _APP_PATH)  # Build an import spec pointing to app/streamlit_app.py.
_MOD = importlib.util.module_from_spec(_SPEC)  # Create a new module object from the import spec.
assert _SPEC and _SPEC.loader  # Ensure the import spec and its loader were created successfully.
_SPEC.loader.exec_module(_MOD)  # Execute the Streamlit app module in the created namespace.
main = _MOD.main  # Re-export the module's main entrypoint function.

if __name__ == "__main__":  # Run main only when this file is executed directly as a script.
    main()  # Invoke the delegated Streamlit app entrypoint.
