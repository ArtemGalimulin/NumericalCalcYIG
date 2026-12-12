# Физика расчёта собственных мод

[Плёнка](#плёнка) · [Частоты и профили](#частоты-и-профили) · [Матрица диска](#матрица-диска) · [Дипольный тензор](#дипольный-тензор) · [Метод диплома](#метод-диплома) · [Проверки](#проверки)

Задаём геометрию, магнитные параметры и приложенное поле. Ищем частоты свободных колебаний и их пространственные профили. [Подробный вывод и пример кода](explanation.md)

## Плёнка

Пишем $\mathbf M=M_s\mathbf s$, где $M_s$ — намагниченность насыщения, а $\mathbf s$ — единичный вектор направления. Работаем в СИ: $H$ и $M_s$ в А/м, $\mu_0 H$ в Т, $\gamma>0$ в рад/(с·Т). Здесь $\mu_0$ — магнитная постоянная, $\gamma$ — модуль гиромагнитного отношения. При нулевых обмене, анизотропии и затухании уравнение Ландау–Лифшица имеет вид

$$
\dot{\mathbf s}=-\gamma\mu_0\,\mathbf s\times\mathbf H_{\mathrm{eff}},
\qquad \mathbf H_{\mathrm{eff}}=\mathbf H_{\mathrm{ext}}+\mathbf H_d .
$$

В бесконечной плёнке, намагниченной по нормали $\hat{\mathbf z}$, внутреннее поле $H_0=H_{\mathrm{ext}}-M_s$. Однородный поперечный наклон даёт $\delta\mathbf H_d=0$. Подставляем $\mathbf s\simeq(u_x,u_y,1)$ и $\mathbf H_{\mathrm{eff}}=H_0\hat{\mathbf z}$. Так получаем матрицу движения из двух уравнений.

$$
\dot u_x=-\omega_0u_y,\qquad \dot u_y=\omega_0u_x
\quad\Longrightarrow\quad
\dot{\mathbf u}=L\mathbf u,\qquad
L=\omega_0\underbrace{\begin{pmatrix}0&-1\\1&0\end{pmatrix}}_{J_\perp},
\quad \omega_0=\gamma\mu_0H_0 .
$$

## Частоты и профили

В одной моде у всех компонент общая угловая частота $\omega_\nu$. Комплексный вектор $\mathbf v_\nu$ хранит их амплитуды и фазы. Подставляем $\mathbf v_\nu e^{-\mathrm i\omega_\nu t}$ в $\dot{\mathbf u}=L\mathbf u$. Производная даёт $-\mathrm i\omega_\nu$, а экспонента сокращается.

$$
L\mathbf v_\nu=\lambda_\nu\mathbf v_\nu,\qquad
\lambda_\nu=-\mathrm i\omega_\nu,\qquad
f_\nu=-\frac{\operatorname{Im}\lambda_\nu}{2\pi},\qquad
\mathbf u_\nu(t)=\operatorname{Re}[\mathbf v_\nu e^{-\mathrm i\omega_\nu t}].
$$

Для устойчивого равновесия без затухания берём одну ветвь из пар $\pm\mathrm i\omega_\nu$, с $\operatorname{Im}\lambda_\nu<0$. При совпадении частот сохраняем независимые профили. Две компоненты собственного вектора на ячейку возвращаем на сетку. По угловой зависимости и радиальным узлам определяем $(m,n)$ там, где они различимы. [Метод динамической матрицы](https://arxiv.org/html/2104.06943v1#S2.SS1)

## Матрица диска

Берём один слой ячеек по толщине и насыщение по нормали. Тензор $\mathsf N_{ij}$ переводит намагниченность источника $j$ в её вклад в поле приёмника $i$. Суммируем поля всех ячеек, включая $j=i$. Для статического поля подставляем $M_s\hat{\mathbf z}$ и берём компоненту $z$. Для динамического подставляем только наклон $\delta\mathbf M_j=M_s\mathbf u_j$.

$$
\mathbf H_{d,i}=-\sum_j\mathsf N_{ij}\mathbf M_j,\qquad
H_{0,i}=H_{\mathrm{ext}}-M_s\sum_j[\mathsf N_{ij}]_{zz},\qquad
\delta\mathbf H_{d,i}=-M_s\sum_j\mathsf N_{ij}\mathbf u_j.
$$

В равновесии $\mathbf s_0$ направлена вдоль поля $\mathbf H_{\mathrm{eff}}^{(0)}=H_0\mathbf s_0$. Из $|\mathbf s|=1$ следует, что малый наклон $\mathbf u$ перпендикулярен $\mathbf s_0$. Подставляем $\mathbf s_0+\mathbf u$ и $H_0\mathbf s_0+\delta\mathbf H_{\mathrm{eff}}$, оставляя первый порядок.

$$
\dot{\mathbf u}=\gamma\mu_0\,\mathbf s_0\times
\bigl(H_0\mathbf u-\delta\mathbf H_{\mathrm{eff}}\bigr).
$$

Для диска $\mathbf s_0=\hat{\mathbf z}$, $\delta\mathbf H_{\mathrm{eff}}=\delta\mathbf H_d$. Подставляем найденное динамическое поле. Два минуса дают плюс, а коэффициент при наклоне $\mathbf u_j$ образует блок $L_{ij}$.

$$
\dot{\mathbf u}_i=\gamma\mu_0J_\perp
\left(H_{0,i}\mathbf u_i+M_s\sum_j\mathsf N_{ij}^{\perp}\mathbf u_j\right)
=\sum_j L_{ij}\mathbf u_j,\qquad
L_{ij}=\gamma\mu_0J_\perp
\left[H_{0,i}\delta_{ij}I_2+M_s\mathsf N_{ij}^{\perp}\right].
$$

Здесь $\mathsf N_{ij}^{\perp}$ — блок по $x,y$, $I_2$ — единичная матрица. Множитель $\delta_{ij}$ равен $1$ при $i=j$ и $0$ иначе. Он помещает статическое поле в диагональные блоки. Пары $(u_{ix},u_{iy})$ записываем подряд в столбец $\mathbf u$ длины $2N$ и решаем ту же собственную задачу, что и для плёнки. [Сборка блока на двух ячейках](explanation.md#как-получается-матрица-движения-диска)

## Дипольный тензор

Для собственного поля в магнитостатическом приближении $\nabla\times\mathbf H_d=0$, поэтому $\mathbf H_d=-\nabla\phi$. Закон Гаусса даёт

$$
\nabla\cdot\mathbf B_d=0,\qquad
\mathbf B_d=\mu_0(\mathbf H_d+\mathbf M)
\quad\Longrightarrow\quad
-\nabla^2\phi=-\nabla\cdot\mathbf M .
$$

Вне магнита $\mathbf M=0$, а на бесконечности $\phi\to0$. На границе потенциал непрерывен и $\partial_n\phi_{\mathrm{out}}-\partial_n\phi_{\mathrm{in}}=-\mathbf M\cdot\mathbf n$. Площадка грани $\Delta S$ даёт поток $q=(\mathbf M\cdot\mathbf n)\Delta S$. В точечном приближении $H_\ell=q/(4\pi\ell^2)$, откуда $\phi=qG_0$, где $G_0=1/(4\pi\ell)$, $\ell=|\mathbf r-\mathbf r'|$ и $-\nabla^2G_0=\delta(\mathbf r-\mathbf r')$. [Вывод от Максвелла до потенциала](explanation.md#вывод-дипольного-поля)

У однородной ячейки $j$ складываем вклады её граней $\partial V_j$. Затем усредняем $a$-компоненту поля по объёму $V_i$. По теореме Гаусса–Остроградского среднее от производной заменяется интегралом по граням $i$.

$$
\phi_j(\mathbf r)=\int_{\partial V_j}G_0(\mathbf r-\mathbf r')(\mathbf M_j\cdot\mathbf n_j)\,dS',
\qquad
[H_{i\leftarrow j}]_a
=-\frac{1}{|V_i|}\int_{V_i}\partial_{r_a}\phi_j\,dV
=-\frac{1}{|V_i|}\int_{\partial V_i}\phi_j n_{i,a}\,dS .
$$

Подставляем $\phi_j$ и выносим $M_{j,b}$ из интегралов. Получаем тензор, где $a$ задаёт компоненту поля, $b$ — компоненту намагниченности, а $n_{i,a},n_{j,b}$ — компоненты наружных нормалей.

$$
[H_{i\leftarrow j}]_a=-\sum_b[\mathsf N_{ij}]_{ab}M_{j,b},
\qquad
[\mathsf N_{ij}]_{ab}=\frac{1}{4\pi|V_i|}
\int_{\partial V_i}\int_{\partial V_j}
\frac{n_{i,a}(\mathbf r)n_{j,b}(\mathbf r')}{|\mathbf r-\mathbf r'|}\,dS'\,dS .
$$

### Формулы Ньюэлла

Для одинаковых прямоугольных ячеек размеры вдоль осей равны $h_x,h_y,h_z$, объём $V=h_xh_yh_z$, смещение центров $(X,Y,Z)=\mathbf r_i-\mathbf r_j$. Индексы $p,q,k$ перебирают сдвиги по $x,y,z$ соответственно. По каждой оси веса равны $w_{-1}=1$, $w_0=-2$, $w_1=1$.

$$
[\mathsf N_{ij}]_{ab}
=-\frac{1}{4\pi V}\sum_{p,q,k=-1}^{1} w_p w_q w_k\,
P_{ab}(X+p h_x,\,Y+q h_y,\,Z+k h_z).
$$

Здесь $F$ и $G$ — первообразные Ньюэлла для параллельных и перпендикулярных граней соответственно.

| Компонента | Нормаль к граням приёмника | Нормаль к граням источника | $P_{ab}(X,Y,Z)$ |
| --- | --- | --- | --- |
| $xx$ | $x$ | $x$ | $F(X,Y,Z)$ |
| $yy$ | $y$ | $y$ | $F(Y,X,Z)$ |
| $zz$ | $z$ | $z$ | $F(Z,X,Y)$ |
| $xy$ | $x$ | $y$ | $G(X,Y,Z)$ |
| $yx$ | $y$ | $x$ | $G(Y,X,Z)$ |
| $xz$ | $x$ | $z$ | $G(X,Z,Y)$ |
| $zx$ | $z$ | $x$ | $G(Z,X,Y)$ |
| $yz$ | $y$ | $z$ | $G(Y,Z,X)$ |
| $zy$ | $z$ | $y$ | $G(Z,Y,X)$ |

Для всех пар с одинаковым вектором смещения используем один тензор. [Подробный вывод](explanation.md#от-интеграла-по-граням-к-формулам-ньюэлла) · [Ньюэлл и соавторы](https://doi.org/10.1029/93JB00694)

### Первообразные Ньюэлла

Пусть $\rho=\sqrt{x^2+y^2+z^2}$. Чтобы получить $F$, интегрируем ядро $1/\rho$ дважды по $y$ и дважды по $z$. Для $G$ интегрируем один раз по $x$, один по $y$ и дважды по $z$. Поэтому

$$
\frac{\partial^4 F}{\partial y^2\,\partial z^2}=\frac1\rho,
\qquad
\frac{\partial^4 G}{\partial x\,\partial y\,\partial z^2}=\frac1\rho.
$$

Явные выражения Ньюэлла ниже фиксируют выбор первообразных. Для $x,y,z>0$ получаем

$$
\begin{aligned}
F(x,y,z)={}&\frac{(2x^2-y^2-z^2)\rho}{6}
-xyz\arctan\frac{yz}{x\rho}\\
&+\frac{y(z^2-x^2)}{2}\operatorname{arsinh}\frac{y}{\sqrt{x^2+z^2}}
+\frac{z(y^2-x^2)}{2}\operatorname{arsinh}\frac{z}{\sqrt{x^2+y^2}} .
\end{aligned}
$$

$$
\begin{aligned}
G(x,y,z)={}&xyz\operatorname{arsinh}\frac{z}{\sqrt{x^2+y^2}}\\
&+\frac{y(3z^2-y^2)}{6}\operatorname{arsinh}\frac{x}{\sqrt{y^2+z^2}}
+\frac{x(3z^2-x^2)}{6}\operatorname{arsinh}\frac{y}{\sqrt{x^2+z^2}}\\
&-\frac{z^3}{6}\arctan\frac{xy}{z\rho}
-\frac{zy^2}{2}\arctan\frac{xz}{y\rho}
-\frac{zx^2}{2}\arctan\frac{yz}{x\rho}
-\frac{xy\rho}{3}.
\end{aligned}
$$

$F$ чётна по всем трём аргументам. $G$ нечётна по $x$ и $y$ и чётна по $z$. При нулевых аргументах берём непрерывный предел каждого слагаемого. В статье этим функциям соответствуют строчные $f$ и $g$. [Формула (10) для $F$](https://arxiv.org/pdf/1910.07054#page=4) · [Формула (16) для $G$](https://arxiv.org/pdf/1910.07054#page=6)

## Метод диплома

На тетраэдральной сетке используют $\phi=\phi_1+\phi_2$. Внутри магнита решают $\nabla^2\phi_1=\nabla\cdot\mathbf M$ с условием $\partial_n\phi_1=\mathbf M\cdot\mathbf n$. Затем решают $\nabla^2\phi_2=0$ с граничными значениями из поверхностного интеграла. Поле $-\nabla(\phi_1+\phi_2)$ входит в ту же задачу на собственные моды. [Метод Фредкина–Кёлера в дипломе](explanation.md#как-в-дипломе-считают-дипольное-поле)
