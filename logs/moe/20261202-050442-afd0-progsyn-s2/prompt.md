Each block below shows 8 examples of a hidden rule that maps 8 input symbols to 8 output symbols (format: `TAG x1..x8 > y1..y8`). Unseen inputs are 8 symbols drawn uniformly from the same alphabet (26 lowercase letters or 10 digits). For every block, write a Python function `f(x: list[str]) -> list[str]` implementing the rule. Reply with one fenced python code block per job, each preceded by a line `### <job name>`.

### T0
```
T0 y v d e d h y d > y v d e d h y d
T0 m s x r t b e p > m s x r t b e p
T0 e x k v w s u u > e x k v w s u u
T0 g e d x f d y p > g e d x f d y p
T0 a a b u z w a t > a a b u z w a t
T0 h c q f n c e x > h c q f n c e x
T0 q d x b g a m t > q d x b g a m t
T0 m h i d q e o w > m h i d q e o w
```

### T1
```
T1 g e e v c y t a > a t y c v e e g
T1 o t c x d e s x > x s e d x c t o
T1 t p i d u s f i > i f s u d i p t
T1 e x x d a n w z > z w n a d x x e
T1 d p c m n e n v > v n e n m c p d
T1 d d h b i g e d > d e g i b h d d
T1 w g t x n b a k > k a b n x t g w
T1 d s a q p j z k > k z j p q a s d
```

### T2
```
T2 i n j f f k v v > n i f j k f v v
T2 u k f p t v x l > k u p f v t l x
T2 r p j x q r t f > p r x j r q f t
T2 p c f d b d a c > c p d f d b c a
T2 o v x b y g i f > v o b x g y f i
T2 w q c c b i t g > q w c c i b g t
T2 k u k b n z k i > u k b k z n i k
T2 y d u x j w o e > d y x u w j e o
```

### T3
```
T3 h c d z f f e r > k f g c i i h u
T3 p j j n h z i c > s m m q k c l f
T3 u x o p n s g e > x a r s q v j h
T3 g u g x b r s e > j x j a e u v h
T3 s p i r u x d w > v s l u x a g z
T3 i f b x c q r z > l i e a f t u c
T3 y d b h u z n i > b g e k x c q l
T3 t y a c m s b h > w b d f p v e k
```

### T4
```
T4 1 1 1 8 2 6 5 5 > 2 2 2 9 3 7 6 6
T4 4 3 7 2 4 1 1 1 > 5 4 8 3 5 2 2 2
T4 1 4 7 0 5 0 1 0 > 2 5 8 1 6 1 2 1
T4 8 1 2 3 9 2 7 9 > 9 2 3 4 0 3 8 0
T4 8 0 4 3 6 5 2 9 > 9 1 5 4 7 6 3 0
T4 1 7 1 0 0 3 8 7 > 2 8 2 1 1 4 9 8
T4 9 4 8 8 3 5 3 4 > 0 5 9 9 4 6 4 5
T4 5 6 3 9 5 5 9 6 > 6 7 4 0 6 6 0 7
```

### T5
```
T5 8 2 4 4 1 3 9 4 > 8 8 8 8 8 8 9 9
T5 0 2 8 4 2 0 2 6 > 0 2 8 8 8 8 8 8
T5 6 8 2 2 2 9 7 2 > 6 8 8 8 8 9 9 9
T5 6 2 4 4 2 9 9 4 > 6 6 6 6 6 9 9 9
T5 6 6 8 0 4 9 2 1 > 6 6 8 8 8 9 9 9
T5 4 1 6 9 9 3 0 1 > 4 4 6 9 9 9 9 9
T5 6 2 6 2 8 9 8 0 > 6 6 6 6 8 9 9 9
T5 3 0 9 6 4 7 3 0 > 3 3 9 9 9 9 9 9
```

### T6
```
T6 k y p w k v o e > e k y p w k v o
T6 e l x b u r k a > a e l x b u r k
T6 a m x j d f j f > f a m x j d f j
T6 e u n u a c c u > u e u n u a c c
T6 a s b r v k p x > x a s b r v k p
T6 y n m d w t y e > e y n m d w t y
T6 v f r m s d g i > i v f r m s d g
T6 b f r k s m x y > y b f r k s m x
```

### T7
```
T7 8 4 6 1 4 1 1 3 > 6 8 2 2 8 2 2 6
T7 1 2 7 8 2 6 5 9 > 2 4 4 6 4 2 0 8
T7 5 3 1 4 7 0 4 3 > 0 6 2 8 4 0 8 6
T7 8 1 0 9 4 2 0 8 > 6 2 0 8 8 4 0 6
T7 6 5 0 3 7 9 4 0 > 2 0 0 6 4 8 8 0
T7 7 4 6 1 7 4 5 5 > 4 8 2 2 4 8 0 0
T7 3 3 0 6 5 4 8 5 > 6 6 0 2 0 8 6 0
T7 0 4 7 6 5 9 4 8 > 0 8 4 2 0 8 8 6
```

### U1
```
T3 h c d z f f e r > m h i e k k j w
T3 p j j n h z i c > u o o s m e n h
T3 u x o p n s g e > z c t u s x l j
T3 g u g x b r s e > l z l c g w x j
T3 s p i r u x d w > x u n w z c i b
T3 i f b x c q r z > n k g c h v w e
T3 y d b h u z n i > d i g m z e s n
T3 t y a c m s b h > y d f h r x g m
```

### U2
```
T8 l a t u l u a l > o z g f o f z o
T8 s r m f o g h r > h i n u l t s i
T8 x e i t m s u w > c v r g n h f d
T8 l n a h c g n u > o m z s x t m f
T8 r n o u v r p j > i m l f e i k q
T8 u m w r w o m l > f n d i d l n o
T8 f v v a v w s v > u e e z e d h e
T8 p x b h i q o l > k c y s r j l o
```

### U3
```
T9 j m i z d b g m > e b k u l p a b
T9 p m h v a s g y > o b t i j w a n
T9 s i m y d c d l > w k b n l r l z
T9 o s v e d n q n > x w i v l m s m
T9 g d j t l f l a > a l e f z g z j
T9 e k q a b c f q > v c s j p r g s
T9 c g k o t m w h > r a c x f b q t
T9 p c w b e n t u > o r q p v m f d
```

### U4
```
T4 1 1 1 8 2 6 5 5 > 3 3 3 4 6 8 5 5
T4 4 3 7 2 4 1 1 1 > 2 9 1 6 2 3 3 3
T4 1 4 7 0 5 0 1 0 > 3 2 1 0 5 0 3 0
T4 8 1 2 3 9 2 7 9 > 4 3 6 9 7 6 1 7
T4 8 0 4 3 6 5 2 9 > 4 0 2 9 8 5 6 7
T4 1 7 1 0 0 3 8 7 > 3 1 3 0 0 9 4 1
T4 9 4 8 8 3 5 3 4 > 7 2 4 4 9 5 9 2
T4 5 6 3 9 5 5 9 6 > 5 8 9 7 5 5 7 8
```

### U5
```
T10 s w k e w r c s > t d s x f l x t
T10 f z n g q a j p > q k b r h o a g
T10 w f b a z v y o > p z w a b c g x
T10 x c e d f n s v > w t o g e f d y
T10 s m q e s j r l > m s k t f r n t
T10 f w l i x g p q > r q h y j m x g
T10 y o g f w e a x > y b f x g h p z
T10 c q v s m c n m > n o d n t w r d
```

### U6
```
T1 g e e v c y t a > v c y t a g e e
T1 o t c x d e s x > x d e s x o t c
T1 t p i d u s f i > d u s f i t p i
T1 e x x d a n w z > d a n w z e x x
T1 d p c m n e n v > m n e n v d p c
T1 d d h b i g e d > b i g e d d d h
T1 w g t x n b a k > x n b a k w g t
T1 d s a q p j z k > q p j z k d s a
```

### H1
```
T8 l a t u l u a l > m c w y q a h t
T8 s r m f o g h r > t t p j t m o z
T8 x e i t m s u w > y g l x r y b e
T8 l n a h c g n u > m p d l h m u c
T8 r n o u v r p j > s p r y a x w r
T8 u m w r w o m l > v o z v b u t t
T8 f v v a v w s v > g x y e a c z d
T8 p x b h i q o l > q z e l n w v t
```

### H2
```
T8 4 0 7 7 4 8 0 4 > 4 7 4 1 2 8 4 4
T8 7 6 4 2 5 2 3 6 > 3 0 6 7 7 5 9 6
T8 8 1 3 7 4 6 7 8 > 9 4 0 1 0 3 5 8
T8 4 5 0 2 1 2 5 7 > 9 5 2 3 3 7 2 7
T8 6 5 5 8 8 6 5 3 > 1 0 3 6 4 1 8 3
T8 8 4 8 6 8 5 4 4 > 2 2 4 4 3 9 8 4
T8 2 8 8 0 8 8 7 8 > 0 6 8 8 6 5 5 8
T8 6 9 0 2 3 6 5 4 > 5 9 2 5 9 1 9 4
```

### H3
```
T8 4 0 7 7 4 8 0 4 > 4 4 1 8 2 0 0 4
T8 7 6 4 2 5 2 3 6 > 7 3 7 9 4 6 9 5
T8 8 1 3 7 4 6 7 8 > 8 9 2 9 3 9 6 4
T8 4 5 0 2 1 2 5 7 > 4 9 9 1 2 4 9 6
T8 6 5 5 8 8 6 5 3 > 6 1 6 4 2 8 3 6
T8 8 4 8 6 8 5 4 4 > 8 2 0 6 4 9 3 7
T8 2 8 8 0 8 8 7 8 > 2 0 8 8 6 4 1 9
T8 6 9 0 2 3 6 5 4 > 6 5 5 7 0 6 1 5
```

### H4
```
T8 4 0 7 7 4 8 0 4 > 0 0 4 4 4 7 7 8
T8 7 6 4 2 5 2 3 6 > 2 2 3 4 5 6 6 7
T8 8 1 3 7 4 6 7 8 > 1 3 4 6 7 7 8 8
T8 4 5 0 2 1 2 5 7 > 0 1 2 2 4 5 5 7
T8 6 5 5 8 8 6 5 3 > 3 5 5 5 6 6 8 8
T8 8 4 8 6 8 5 4 4 > 4 4 4 5 6 8 8 8
T8 2 8 8 0 8 8 7 8 > 0 2 7 8 8 8 8 8
T8 6 9 0 2 3 6 5 4 > 0 2 3 4 5 6 6 9
```

### H5
```
T8 4 0 7 7 4 8 0 4 > 3 2 2 2 3 1 2 3
T8 7 6 4 2 5 2 3 6 > 1 2 1 2 1 2 1 2
T8 8 1 3 7 4 6 7 8 > 2 1 1 2 1 1 2 2
T8 4 5 0 2 1 2 5 7 > 1 2 1 2 1 2 2 1
T8 6 5 5 8 8 6 5 3 > 2 3 3 2 2 2 3 1
T8 8 4 8 6 8 5 4 4 > 3 3 3 1 3 1 3 3
T8 2 8 8 0 8 8 7 8 > 1 5 5 1 5 5 1 5
T8 6 9 0 2 3 6 5 4 > 2 1 1 1 1 2 1 1
```

### H6
```
T8 l a t u l u a l > w l e f w f l w
T8 s r m f o g h r > k j e x g y z j
T8 x e i t m s u w > u b f q j p r t
T8 l n a h c g n u > w y l s n r y f
T8 r n o u v r p j > i e f l m i g a
T8 u m w r w o m l > o g q l q i g f
T8 f v v a v w s v > k a a f a b x a
T8 p x b h i q o l > e m q w x f d a
```