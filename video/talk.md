# Video talk text

About 4:40 in total.

## 0:00 Slide 1: Title

Section in the paper: Abstract

Hi, my name is Sabiha. Today I am going to tell you about my deep learning project. It starts with one question. When something fails on an aircraft, can a model understand it from the instruments and tell the pilot what to do?

## 0:25 Slide 2: The problem

Section in the paper: Introduction

Alerts usually start when one value passes a limit. But in some failures, each value looks normal on its own. The pilot must read them together, at a busy moment. In 2001, on Air Transat Flight 236, a fuel leak was recognized too late, and both engines stopped.

## 0:50 Slide 3: AURA

Section in the paper: Introduction, Acknowledgment

AURA is a cockpit interface that we developed as a team. The first version used hand-written rules. In this project, I tested a learning model instead. It only gives recommendations. The pilot makes the decision.

## 1:10 Slide 4: Example

Section in the paper: Introduction

For example, the tube that measures speed is blocked. The instrument says we are slowing down, but the aircraft is speeding up. You see this only if you read both values.

## 1:25 Slide 5: Proof of concept

Section in the paper: Introduction (contributions)

This is a proof of concept, not a product. It has three contributions: a dataset with both flight phase and failure labels, a model that recognizes both, with measured confidence, and a second model that recommends one of six pilot actions.

## 1:50 Slide 6: Data

Section in the paper: Data

I could not find an open dataset with both labels. So I generated 800 flights in the JSBSim simulator and started a failure in most of them. I used 560 for training, 120 for validation, and 120 for testing. I also made 150 flights with severe weather.

## 2:15 Slide 7: Method

Section in the paper: Method

The first model looks at the last 30 seconds and gives the phase and the failure. The second looks at the last 60 seconds. To train it, I split the same flight into six branches, one for each action, and recorded how each one ended.

## 2:40 Slide 8: Result 1: What is wrong?

Section in the paper: Failure Recognition, Tables I and II, Fig. 2

The hand-written rules scored 0.50 and missed 39 of 94 failures. The best single model is the 1D-CNN, with about 0.90. Gradient boosting is close, but it gives more than two false alarms per hour. The 1D-CNN gives one in 20 hours. In severe weather, gradient boosting is better, and both give many false alarms. Slow altimeter drift is the hardest failure. The model recognized only 16 percent of it.

## 3:15 Slide 9: Demo

Section in the paper: Failure Recognition

Here, an engine stops. The model notices it in one second. Here, the speed reading fails. This takes about 25 seconds. If the model is not sure, it stays silent.

## 3:45 Slide 10: Result 2: What should the pilot do?

Section in the paper: Action Recommendation, What Did Not Work, Table IV

I tested the second model on 500 new flights. Without a recommendation, 79 flights were lost. The model saved all of them, but a simple rule did the same. The model is better only in the average penalty. One check did not pass. I trained a model on shuffled outcomes. It was supposed to fail, but it saved 23 of 52 flights.

## 4:20 Slide 11: Conclusion

Section in the paper: Discussion, Conclusion

The idea is promising in simulation, but it is not ready for real flights. No pilots tested it. The next step is a hybrid dataset, with simulation and real flight data. Thank you for watching.
