#!/bin/sh

cd ./input

# make_input_data.cpp をコンパイルし、明示的に make_input_data という名前の実行ファイルを生成する
# -o オプションで出力ファイル名を指定することで、デフォルトの a.out ではなく、
# 分かりやすい名前で実行ファイルを生成します。
g++ make_input_data.cpp -o make_input_data -fopenmp -std=c++20 -I../include # -Iincludeを-I../includeに変更
# make_input_fem.cpp は使わないのでコメントアウトのまま

# 生成された make_input_data 実行ファイルを実行する
./make_input_data

cd ../