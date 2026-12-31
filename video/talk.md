# Video talk text

**Slide 1.** Hi, my name is Sabiha, and today I'm going to tell you about my deep learning project. My question is simple: when something fails on an aircraft, can a model see it and help the pilot?

**Slide 2.** So, why is this a problem? A cockpit has many instruments, and sometimes each one looks normal. The pilot must read them together, and that is hard at a busy moment.

**Slide 3.** This is why we made AURA, our team project. The first version used simple rules, but in this project I tried a model that learns. It only helps, and the pilot still makes the decision.

**Slide 4.** Let me give you an example. Here, the speed tube is blocked. The black line goes down, so the pilot thinks the aircraft is slow, but the blue line shows that it is really going faster.

**Slide 5.** So I wanted to test this idea, as a proof of concept.

**Slide 6.** First, I needed data, but I could not find a dataset for this. So I made 800 flights in a simulator and started a failure in most of them. I used 560 flights for training, and I tested on flights that the model never saw.

**Slide 7.** Now, the deep learning part. My main model is a 1D-CNN. The input is the last 30 seconds of the instruments. The model has three convolution layers. They slide over time and look for patterns, for example, one speed goes down while the other goes up. I used dilation, so the last layer can see almost the whole window. At the end there are two heads: one gives the flight phase, and the other gives the failure. I trained it with cross-entropy loss and the AdamW optimizer for 8 epochs. The second model uses three of these CNNs with gradient boosting, and it learns the result of each action.

**Slide 8.** And what happened? The simple rules got 0.50, but my CNN got 0.90. I also tried a GRU and an LSTM, and they got 0.88. But the CNN gave fewer false alarms, only one in 20 hours. It was not perfect: in bad weather gradient boosting was better, and slow altimeter drift was hard to find.

**Slide 9.** Then I changed the model to see what matters. A shorter or longer window gave almost the same score. But when I added three times more noise, the CNN got 0.83, and gradient boosting fell to 0.70.

**Slide 10.** Now let me show you. Here the engine stops, and the model sees it in one second. And here the speed reading fails, and this time it needs about 25 seconds.

**Slide 11.** After that, I tested the second model on 500 new flights. Without help, 79 flights were lost, but the model saved all of them. To be honest, a simple rule did the same. Also, one of my checks failed, and I explain this in the paper.

**Slide 12.** So, the idea works in simulation, but it is not ready for real flights. The next step is to use real flight data and to ask pilots what they think. Thank you for watching.
