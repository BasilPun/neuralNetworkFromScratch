import numpy as np
class Layer_Dense:
    def __init__(self, n_inputs, n_neurons):
        #hwats the size of the input?
        #how many neurons we want?
        #randn will create a matrix of random weights according to size
        self.weights = 0.1 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
        pass
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases


    #with chain rule we get the main part of all this
    #for a tiny change in weights & biases, how much does cost change?
    #dLoss/dweights2 = dLoss/dSoftmax · dSoftmax/ddense2 · ddense2/dweights2
    #dLoss/dweights1 = dLoss/dSoftmax · dSoftmax/ddense2 · ddense2/dReLU · dReLU/ddense1 · ddense1/dweights1
    def backward(self, dvalues):
        #dvalues contains info about how much this weight affected loss
        #whenw e dot product, matches up loss to it's respective weight
        self.dweights = np.dot(self.inputs.T, dvalues)

         #each bias will be dy/dbias = 1
         #get an array of how much each bias affected results
         #[bias1 loss, bias2 loss, bias3 loss .... .]
        self.dbiases = np.sum(dvalues, axis = 0, keepdims= True)

        #how much did each input affect the loss?
        #pass the gradient back to previous layer
        #for them to find out how much their weights contributed to loss
        self.dinputs = np.dot(dvalues, self.weights.T)


        



class Activation_ReLu:
    def forward(self, inputs):
        #if less than 0, clip.
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()

        #if it was clipped when going forward, reclip it to 0.
        self.dinputs[self.inputs <= 0] = 0


class Activation_Softmax:
    def forward(self, inputs):
        #turn them into exp and - max value off to prevent overflowing.
        exp_values = np.exp(inputs - np.max(inputs, axis = 1, keepdims= True))
        #find probability by doing value/(all value) = %
        probabilities = exp_values/ np.sum(exp_values, axis = 1, keepdims= True)
        self.output = probabilities

class Loss:
    def calculate(self, output, y):
        sample_losses = self.forward(output, y)
        data_loss = np.mean(sample_losses)
        return data_loss

class Loss_CategoricalCrossantrophy(Loss):
    def forward(self, y_pred, y_true):
        samples = len(y_pred)
        #to prevent ln(0) which = inf
        y_pred_clipped = np.clip(y_pred, 1e-7, 1-1e-7)

        #if scalar values are passed
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples), y_true]

        # if one hot encoded values are passed
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(y_pred_clipped * y_true, axis = 1)

        negative_log_likelihoods = -np.log(correct_confidences)
        return negative_log_likelihoods

class softMaxAndLossCategorical:
    #when soft max and loss categorical are paired together, in back prop
    #it becomes very easy because the derivative of each is very complex but when
    #done in pair the result is just 1 - predicted value.
    def __init__(self):
        self.activation = Activation_Softmax()
        self.loss = Loss_CategoricalCrossantrophy()

    def forward(self, inputs, y_true):
        self.activation.forward(inputs)
        self.output = self.activation.output
        return self.loss.calculate(self.output, y_true)
    
    def backward(self, dvalues, y_true):
        samples = len(dvalues)
        if len(y_true.shape) == 2:
            #convert one-hot to scalar
            y_true = np.argmax(y_true, axis = 1)
        
        #finding where we want to alter
        self.dinputs = dvalues.copy()
        #minus one from the correct sample. When this happens, 
        #we get a negative for correct sample and tell the computer to
        #make sure this becomes higher and the rest become lower.
        self.dinputs[range(samples), y_true] =  self.dinputs[range(samples), y_true] - 1
        #make sure numbers dont go too large
        self.dinputs = self.dinputs / samples 

class Optimiser_SGD:
    #1.0 is a good starting point, with numbers too high, too big steps
    #w numbers too low, slow learning rate
    def __init__(self, learning_rate=1.0):
        self.learning_rate = learning_rate

    # if weights/biases are too high(positive), minus them off
    # if they are too low(negative), add onto them
    def update_params(self, layer):
        layer.weights -= self.learning_rate * layer.dweights
        layer.biases  -= self.learning_rate * layer.dbiases


def create_spiral_data(points, classes):
    #create nx2 array where n = classes amount
    X = np.zeros((points * classes, 2))
    #create 1xn array. will have spiral distinction here
    y = np.zeros(points * classes, dtype = 'uint8')
    for class_n in range(classes):
        #break them into equal amount of points / spiral
        ix = range(points * class_n, points * (class_n + 1))
        #equal spacing for the spirals
        r = np.linspace(0.0, 1, points)
        #get radians for each of the spacing points
        t = np.linspace(class_n * 4, (class_n + 1) * 4, points) + np.random.randn(points) * 0.2
        #sin r for the x and cos r for the y, gives us the sprial
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        #classify which group this spiral is in
        y[ix] = class_n
    return X, y

###Getting data
#100 points in each arm of it's 3 arms in spiral
X, Y = create_spiral_data(100, 3)
#X will go through the machine for it to learn off of
#Y is answer set

### Network set-up 
#2 inputs 64 neurons in this layer, put input through reLu here
layer1 = Layer_Dense(2, 64)
activation1 = Activation_ReLu()

#64 inputs and 3 outputs
layer2 = Layer_Dense(64, 3)
#activation2 = Activation_Softmax()
#lossFunction = Loss_CategoricalCrossantrophy()
lossActivation = softMaxAndLossCategorical()
optimiser = Optimiser_SGD(learning_rate=1.0)

for epoch in range(10001):
    layer1.forward(X)
    activation1.forward(layer1.output)

    #relu output
    layer2.forward(activation1.output)
    #put it through soft max

    #calc for loss between softmax output & ans: Y
    loss = lossActivation.forward(layer2.output, Y)

    predictions = np.argmax(lossActivation.output, axis = 1)
    accuracy = np.mean(predictions == Y)


    if epoch % 1000 == 0:
        print(f"Round{epoch} Loss:     {loss:.4f}")
        print(f"Round{epoch} Accuracy: {accuracy * 100:.1f}%")

    #backwards
    #going back from softmax and categorical together for convinience
    lossActivation.backward(lossActivation.output, Y)
    #find out how much each weight contributed to the loss
    layer2.backward(lossActivation.dinputs)

    #going back from Relu
    activation1.backward(layer2.dinputs)
    #find out how much each weight contributed from this layer to the loss
    layer1.backward(activation1.dinputs)

    #off the found out values, adjust them slightly to 
    #hopfully be nearer to desired result
    optimiser.update_params(layer1)
    optimiser.update_params(layer2)

#LETS TEST IT!
X_TEST, Y_TEST = create_spiral_data(100,3)

#push it forward
layer1.forward(X_TEST)
activation1.forward(layer1.output)
layer2.forward(activation1.output)
loss_test = lossActivation.forward(layer2.output, Y_TEST)

#calc loss and prediction
predictions = np.argmax(lossActivation.output, axis=1)
accuracy_test = np.mean(predictions == Y_TEST)

print(f"Test loss:     {loss_test:.4f}")
print(f"Test accuracy: {accuracy_test*100:.1f}%")