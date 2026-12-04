### T0
```python
def f(x):
    return list(x)
```

### T1
```python
def f(x):
    return x[::-1]
```

### T2
```python
def f(x):
    y = list(x)
    for i in range(0, len(y) - 1, 2):
        y[i], y[i+1] = y[i+1], y[i]
    return y
```

### T3
```python
def f(x):
    return [chr((ord(c) - 97 + 3) % 26 + 97) for c in x]
```

### T4
```python
def f(x):
    return [str((int(c) + 1) % 10) for c in x]
```

### T5
```python
def f(x):
    out = []
    m = None
    for c in x:
        v = int(c)
        m = v if m is None else max(m, v)
        out.append(str(m))
    return out
```

### T6
```python
def f(x):
    return [x[-1]] + list(x[:-1])
```

### T7
```python
def f(x):
    return [str((int(c) * 2) % 10) for c in x]
```

### U1
```python
def f(x):
    return [chr((ord(c) - 97 + 5) % 26 + 97) for c in x]
```

### U2
```python
def f(x):
    return [chr(25 - (ord(c) - 97) + 97) for c in x]
```

### U3
```python
def f(x):
    m = {'a':'j','b':'p','c':'r','d':'l','e':'v','f':'g','g':'a','h':'t','i':'k',
         'j':'e','k':'c','l':'z','m':'b','n':'m','o':'x','p':'o','q':'s','r':'h',
         's':'w','t':'f','u':'d','v':'i','w':'q','x':'y','y':'n','z':'u'}
    return [m.get(c, c) for c in x]
```

### U4
```python
def f(x):
    return [str((int(c) * 3) % 10) for c in x]
```

### U5
```python
def f(x):
    return [chr((ord(c) - 97 + 1) % 26 + 97) for c in x[::-1]]
```

### U6
```python
def f(x):
    return list(x[3:]) + list(x[:3])
```

### H1
```python
def f(x):
    return [chr((ord(c) - 97 + i + 1) % 26 + 97) for i, c in enumerate(x)]
```

### H2
```python
def f(x):
    n = len(x)
    out = []
    for i in range(n):
        if i + 1 < n:
            out.append(str((int(x[i]) + int(x[i+1])) % 10))
        else:
            out.append(x[i])
    return out
```

### H3
```python
def f(x):
    out = []
    s = 0
    for c in x:
        s = (s + int(c)) % 10
        out.append(str(s))
    return out
```

### H4
```python
def f(x):
    return sorted(x)
```

### H5
```python
def f(x):
    return [str(x.count(c)) for c in x]
```

### H6
```python
def f(x):
    k = ord(x[0]) - 97
    return [chr((ord(c) - 97 + k) % 26 + 97) for c in x]
```