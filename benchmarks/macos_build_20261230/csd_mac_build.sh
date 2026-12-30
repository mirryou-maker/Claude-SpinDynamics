export PATH=/opt/homebrew/bin:$HOME/work/venv/bin:$PATH
cd ~/work/csd_mac
echo "== versions"; sw_vers; clang --version | head -1; cmake --version | head -1; ninja --version; python3 --version; pkgutil --pkg-info=com.apple.pkg.CLTools_Executables | grep version; brew list --versions fftw libomp pybind11 2>/dev/null; xcodebuild -version 2>&1 | head -2
echo "== configure"; cmake --preset macos-clang > ~/work/csd_mac_cfg.log 2>&1; echo cfg=$?
echo "== build"; cmake --build build/macos-clang -j"$(sysctl -n hw.ncpu)" > ~/work/csd_mac_build.log 2>&1; echo build=$?; grep -ci warning ~/work/csd_mac_build.log
echo "== unit_tests"; ./build/macos-clang/bin/unit_tests 2>&1 | tail -4
echo "== pytest"; python3 -m pytest tests/python -q 2>&1 | tail -3
echo "== hello"; python3 examples/hello_micromag.py 2>&1 | tail -3
echo "== layered"; ./build/macos-clang/bin/unit_tests "[layered]" 2>&1 | tail -2
