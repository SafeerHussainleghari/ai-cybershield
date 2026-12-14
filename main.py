from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import random
r = random.Random(42)
X = [[r.randint(1,1000), r.randint(1,100), r.randint(0,50)] for _ in range(500)]
y = [int(a > 700 and c > 20 or b > 90) for a,b,c in X]
a,b,c,d = train_test_split(X,y,test_size=.2,random_state=42)
model = RandomForestClassifier(random_state=42).fit(a,c)
print('Synthetic test accuracy:',accuracy_score(d,model.predict(b)))
print('Demo prediction:',model.predict([[900,30,40]])[0])
