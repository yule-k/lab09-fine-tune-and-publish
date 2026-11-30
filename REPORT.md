# Should we use the fine-tuned model to sort support tickets?

**Result.** With 300 labelled tickets, the fine-tuned model (DistilBERT) put
91.5% of validation tickets in the right queue, on average over three runs. The simple word-based model (TF-IDF) got 85.6%. On the test tickets, which I scored only once, the fine-tuned model got 89.2% and the simple model 85.8%.

**Where it helped and where it did not.** The learning curve shows that the gain needs enough data. At 300 examples, the fine-tuned model's worst run (90.0%) was better than the simple model's best run (88.3%), so the gap is not luck. At 100 examples the ranges overlap, so there is no clear winner. At 50 examples the fine-tuned model was the weakest trained model on average (65.8%), and its runs went from 50.8% to 74.2%. Training only the last layer was cheaper, but it beat the simple model only at 50 examples.

**Why.** First, some tickets are vague, like "I am not happy with the service." Their label cannot be known from the text, so even a person would have to guess. Second, the data repeats itself: 55 of the 240 test tickets have the same text as a training ticket. This probably helps the simple model most, which fits with its bigger drop on my own messages. Third, small samples are noisy. I did not check one thing: I chose the learning rate (how fast the model learns) with 300 examples only, so the weak result at 50 may partly come from that.

**My own 40 messages.** I wrote 40 new messages myself. The fine-tuned model got 85% right and the simple model 72.5%, lower than on the test set by 4 and 13 points. The simple model failed on typos and on new words like "receipt". The fine-tuned model had trouble when the cause and the request were different, for example a broken bike plus a refund request.

**Recommendation.** If we have at least 300 labelled tickets, use the fine-tuned model to suggest a queue, and let an agent confirm it. This would change if the fine-tuned model is not better than the simple model on real customer tickets; then the cheaper model is enough.

**Limits.** All tickets were generated and short; real customer emails are probably longer, and messages are cut at about 40–50 words. My 40 messages were written by one person. The test score comes from one run, and three seeds is a small number.