#!/bin/bash

i=0
for name in data/test-duplicate/*;
do
    i=$((i+1))
    echo "Valeur : $name"
    echo $i
    mv $name data/test-duplicate/img_$i.jpg
done