@echo off
setlocal
cd /d "%~dp0"

set CXXFLAGS=-std=c++20 -O3 -march=native -mavx2 -mfma -mbmi -mpopcnt -DTESLA_STATIC_EXE -DNDEBUG -Isrc

g++ %CXXFLAGS% -c src\search.cpp -o _obj_search.o || exit /b 1
g++ %CXXFLAGS% -c src\main_api.cpp -o _obj_api.o || exit /b 1
g++ %CXXFLAGS% -c src\uci_main.cpp -o _obj_uci.o || exit /b 1
g++ -O3 -static -pthread _obj_uci.o _obj_api.o _obj_search.o -o tesla_tsw.exe || exit /b 1
del /q _obj_search.o _obj_api.o _obj_uci.o

echo Built tesla_tsw.exe
