# Video talk text

Spoken text of the video (3:32), lightly corrected.


**Slide 1.** Hey, my name is Sabiha and I'm going to tell you about my deep learning project today. My project depends on a simple question, actually. When something fails on an aircraft, can a model understand it from the instruments and tell the pilot what to do?

**Slide 2.** So why is this a problem? In a cockpit, there are too many instruments that the pilot needs to see and understand. Sometimes each one of them can look normal, but there can be a problem. But the pilot cannot see it, because he needs to understand all of them together.

**Slide 4.** Let me give you an example from this. In this scenario, our speed tube is blocked. So the pilot thinks, as the black line, he thinks the aircraft slows. But in real life, it actually goes like the blue one. It's really fast. But the pilot cannot see it, because the speed tube is blocked.

**Slide 5.** So I wanted to test this idea. This is a proof of concept, actually.

**Slide 6.** First, I tried to find a dataset, but I couldn't find something that fits perfectly. So I used a simulator, and I made 800 different flights. I used 560 of them for training, and tested new and different scenarios in my model.

**Slide 7.** Now the deep learning part. I used a 1D-CNN as my model. The input was the last 30 seconds of the instruments. The model has three convolution layers. They slide over time and look for the patterns. For example, one speed goes down and the other one goes up. I used dilation, so at the end it can see almost all of the window. At the end, there are two heads, as we can see. I trained it with cross-entropy loss. And the second model uses three CNNs with gradient boosting, and it learns from the result of each action.

**Slide 8.** And what happened? The simple rule-based one got 0.50 points, and my CNN got 0.90 points. I also tried GRU and LSTM. They got almost 0.88 points. But the CNN gave fewer false alarms, only one in 20 hours. It was not perfect. In bad weather, gradient boosting was better, and slow altimeter drift was hard to find.

**Slide 9.** Then I changed the model to see what matters. A shorter and longer window almost got the same score. But when I added three times more noise, the CNN got 0.83, and gradient boosting got 0.70.

**Demo.** Now let me show you. In this scenario, the engine stops, and our model tries to detect it. Here the engine stops, and the model can detect it in just one second. And also in speed reading, it fails, and it finds it in 25 seconds.

**Slide 11.** After that, I tested the second model with 500 different scenarios, different flight simulations. Without help, 79 of them were lost, but the model saved all of them.

**Slide 12.** So the idea works in simulation, but it's not ready for real flights, so we need to improve it. So the next step is to use a real dataset from different datasets. We're gonna make something hybrid. And as a third step, we can ask pilots with VR models. We can test on them.

**Closing.** And I have two teammates, Gamze and Miray, and thank you to them too. And thanks for watching. I hope you like my project.
