### Текущие признаки датасета:
1. Открытость рта 
    mouth_open = dist(upper_lip_mid, lower_lip_mid) / dist(mouth_left, mouth_right)
2. Улыбка (растяжение губ): 
    smile = ( (y_mouth_center - y_left_corner) + (y_mouth_center - y_right_corner) ) / dist(mouth_left, mouth_right)
3. Нахмуренность бровей: 
    Как расстояние между внутренними концами бровей + их высота относительно глаз. 
        brow_distance = dist(brow_inner_left, brow_inner_right) / dist(eye_outer_left, eye_outer_right) 
        brow_eye_gap = avg( y_brow_inner - y_eye_upper )
4. Открытость глаз 
    eye_open = avg( dist(upper_lid, lower_lid) / dist(eye_left, eye_right) )
