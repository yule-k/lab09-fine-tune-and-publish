---
title: Lakeshore Ticket Sorter
emoji: 🚲
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
---

# Lakeshore ticket sorter

Type a short support message to Lakeshore Bike Share and the app suggests a queue: billing, bike_fault, station or account, with a score for each.

The model is https://huggingface.co/heli2062/lakeshore-ticket-sorter, DistilBERT fine-tuned on 300 invented messages. Read its model card before trusting the scores.