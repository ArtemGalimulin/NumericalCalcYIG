# Физика расчёта собственных мод

Сначала разбираем движение без потерь. В [расчёте диска](../calculations/disk.ipynb) и [расчёте с подложкой](../calculations/disk_ggg.ipynb) используем $\alpha=0{,}47\cdot10^{-3}$. В уравнении движения поворот $J$ заменяется на $(J-\alpha I)/(1+\alpha^2)$. [Вывод и связь со временем затухания](direct_problem.md#затухание-гильберта)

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

Для этой же плёнки с затуханием Гильберта получаем простую проверку для численного решателя,

$$
L_\alpha=\frac{\omega_0}{1+\alpha^2}(J_\perp-\alpha I_2),\qquad
f=\frac{\omega_0}{2\pi(1+\alpha^2)},\qquad
\Gamma=\frac{\alpha\omega_0}{1+\alpha^2}.
$$

Поэтому при круговой прецессии относительный сдвиг частоты имеет порядок $\alpha^2$, а скорость затухания пропорциональна $\alpha$ в первом порядке. Для диска решаем собственную задачу целиком.

## Частоты и профили

В одной моде у всех компонент общие частота $f_\nu$ и скорость спада $\Gamma_\nu$. Комплексный вектор $\mathbf v_\nu$ хранит амплитуды и фазы. Подстановка $\mathbf v_\nu e^{\lambda_\nu t}$ в уравнение движения даёт

$$
L_\alpha\mathbf v_\nu=\lambda_\nu\mathbf v_\nu,\qquad
\lambda_\nu=-\Gamma_\nu-2\pi\mathrm i f_\nu,\qquad
\mathbf u_\nu(t)=e^{-\Gamma_\nu t}\operatorname{Re}[\mathbf v_\nu e^{-2\pi\mathrm i f_\nu t}].
$$

Из каждой сопряжённой пары берём $\operatorname{Im}\lambda_\nu<0$. При $\alpha=0$ в устойчивом равновесии $\Gamma_\nu=0$. При совпадении частот сохраняем независимые профили. Две компоненты собственного вектора на ячейку возвращаем на сетку. По угловой зависимости и радиальным узлам определяем $(m,n)$ там, где они различимы. [Метод динамической матрицы](https://arxiv.org/html/2104.06943v1#S2.SS1)

## Матрица диска

### Внешнее, дипольное и возбуждающее поля

Берём один слой из $N$ ячеек и насыщение по нормали $\mathbf s_0=\hat{\mathbf z}$. Уравнение Ландау–Лифшица–Гильберта с безразмерным коэффициентом затухания $\alpha$ имеет вид

$$
\dot{\mathbf s}_i=-\gamma\mu_0\,\mathbf s_i\times\mathbf H_{\mathrm{eff},i}
+\alpha\,\mathbf s_i\times\dot{\mathbf s}_i,\qquad
\mathbf H_{\mathrm{eff},i}=H_{\mathrm{ext}}\hat{\mathbf z}
+\mathbf H_{d,i}+\mathbf h_{\mathrm{gen},i}(t).
$$

$H_{\mathrm{ext}}$ — постоянное поле магнита, $\mathbf H_{d,i}$ — собственное поле диска, а $\mathbf h_{\mathrm{gen},i}$ — переменное СВЧ-поле линии в ячейке $i$. При частоте $\omega=2\pi f$ задаём комплексную амплитуду, которая включает пространственный профиль и фазу поля. Как и дипольное поле, усредняем её по объёму $V_i$ ячейки

$$
\mathbf h_{\mathrm{gen},i}(t)=
\operatorname{Re}\!\left[\widehat{\mathbf h}_{\mathrm{gen},i}(\omega)e^{-\mathrm i\omega t}\right],
\qquad
\widehat{\mathbf h}_{\mathrm{gen},i}(\omega)=
\frac1{|V_i|}\int_{V_i}\widehat{\mathbf h}_{\mathrm{gen}}(\mathbf r,\omega)\,dV.
$$

Если известно распределение тока в линии и применимо магнитоквазистатическое приближение, поле заданного тока можно вычислить по закону Био–Савара

$$
\widehat{\mathbf h}_{\mathrm{gen}}(\mathbf r,\omega)
=\frac1{4\pi}\int
\frac{\widehat{\mathbf j}_{\mathrm{gen}}(\mathbf r',\omega)\times(\mathbf r-\mathbf r')}
{|\mathbf r-\mathbf r'|^3}\,dV'.
$$

$\widehat{\mathbf j}_{\mathrm{gen}}$ — комплексная плотность тока, включая обратный ток. Эта формула даёт $\mathbf H$ в А/м. Частотную зависимость распределения тока задаёт модель линии.

Дипольный тензор $\mathsf N_{ij}$ связывает намагниченность источника $j$ с полем в ячейке $i$. В статическом состоянии $\mathbf M_j=M_s\hat{\mathbf z}$. Для малого наклона $\mathbf s_i=\hat{\mathbf z}+\mathbf u_i+O(|\mathbf u_i|^2)$, где $\mathbf u_i\perp\hat{\mathbf z}$, изменение намагниченности равно $M_s\mathbf u_i$. Поэтому

$$
\mathbf H_{d,i}=-\sum_j\mathsf N_{ij}\mathbf M_j,\qquad
H_{0,i}=H_{\mathrm{ext}}-M_s\sum_j[\mathsf N_{ij}]_{zz},\qquad
\delta\mathbf H_{d,i}=-M_s\sum_j\mathsf N_{ij}\mathbf u_j.
$$

### Линейное уравнение для диска

Подставляем $\mathbf s_i\simeq\hat{\mathbf z}+\mathbf u_i$ и $\mathbf H_{\mathrm{eff},i}=H_{0,i}\hat{\mathbf z}+\delta\mathbf H_{d,i}+\mathbf h_{\mathrm{gen},i}$. При слабом возбуждении $\mathbf u_i$ и $\mathbf h_{\mathrm{gen},i}$ имеют первый порядок малости, поэтому произведения $\mathbf u_i\times\delta\mathbf H_{d,i}$ и $\mathbf u_i\times\mathbf h_{\mathrm{gen},i}$ опускаем. В члене Гильберта оставляем $\alpha\hat{\mathbf z}\times\dot{\mathbf u}_i$. Операция $\hat{\mathbf z}\times$ в плоскости задаётся матрицей $J_\perp=\begin{pmatrix}0&-1\\1&0\end{pmatrix}$ и выбирает только поперечную часть поля генератора.

$$
\begin{aligned}
\dot{\mathbf u}_i
&=\gamma\mu_0J_\perp\left(
H_{0,i}\mathbf u_i+M_s\sum_j\mathsf N_{ij}^{\perp}\mathbf u_j
-\mathbf h_{\mathrm{gen},i}^{\perp}(t)\right)
+\alpha J_\perp\dot{\mathbf u}_i,\\
L_{ij}
&=\gamma\mu_0J_\perp
\left[H_{0,i}\delta_{ij}I_2+M_s\mathsf N_{ij}^{\perp}\right].
\end{aligned}
$$

Здесь $\mathsf N_{ij}^{\perp}$ — блок тензора по $x,y$, $I_2$ — единичная матрица, а $\delta_{ij}=1$ при $i=j$ и $0$ иначе. Собираем пары $(u_{ix},u_{iy})$ в столбец $\mathbf u$ длины $2N$, а поперечное поле генератора — в столбец $\mathbf h_\perp$. Обозначим через $\mathcal J$ блочно-диагональную матрицу с блоками $J_\perp$, а через $L$ — матрицу из блоков $L_{ij}$. Тогда

$$
D_\alpha\dot{\mathbf u}=L\mathbf u-\gamma\mu_0\mathcal J\mathbf h_\perp(t),
\qquad
D_\alpha=I-\alpha\mathcal J,\qquad
D_\alpha^{-1}=\frac{I+\alpha\mathcal J}{1+\alpha^2}.
$$

Здесь $I$ — единичная матрица размера $2N$, а формула для обратной матрицы следует из $\mathcal J^2=-I$. При выключенном генераторе ищем свободные колебания диска

$$
L_\alpha\mathbf v_\nu=\lambda_\nu\mathbf v_\nu,\qquad
L_\alpha=D_\alpha^{-1}L,\qquad
f_\nu=-\frac{\operatorname{Im}\lambda_\nu}{2\pi},\qquad
\Gamma_\nu=-\operatorname{Re}\lambda_\nu .
$$

На ветви $\operatorname{Im}\lambda_\nu<0$ величина $f_\nu$ — частота, $\Gamma_\nu$ — скорость затухания амплитуды, а $\mathbf v_\nu$ — профиль моды. [Динамическая матрица уравнения Ландау–Лифшица–Гильберта](https://doi.org/10.1016/j.jmmm.2024.172179)

### Отклик на заданное поле генератора

На каждой частоте ищем установившееся колебание $\mathbf u(t)=\operatorname{Re}[\widehat{\mathbf u}(\omega)e^{-\mathrm i\omega t}]$. Производная даёт $-\mathrm i\omega$, поэтому получаем систему для комплексного профиля возбуждённых колебаний

$$
\bigl[-\mathrm i\omega D_\alpha-L\bigr]\widehat{\mathbf u}(\omega)
=-\gamma\mu_0\mathcal J\widehat{\mathbf h}_\perp(\omega).
$$

При заданном поле его частотная зависимость входит в правую часть. Через неё определяются амплитуды и фазы возбуждённых мод. Для сравнения с передачей $S_{21}$ учитываем ещё приём колебаний линией. В линейной модели с одним входом и одним выходом

$$
a_{\mathrm{out}}(\omega)=S_{21}^{(0)}(\omega)a_{\mathrm{in}}(\omega)
+\mathcal R_\omega\bigl[\widehat{\mathbf u}(\omega)\bigr],
\qquad
S_{21}(\omega)=\frac{a_{\mathrm{out}}(\omega)}{a_{\mathrm{in}}(\omega)} .
$$

$a_{\mathrm{in}}$ и $a_{\mathrm{out}}$ — комплексные амплитуды волн на входе и выходе, $S_{21}^{(0)}$ — прямая передача линии, $\mathcal R_\omega$ — линейное преобразование колебаний диска в сигнал на выходе. Складываются комплексные сигналы, поэтому положение минимума $|S_{21}|$ может отличаться от собственной частоты. [СВЧ-передача в магнонной системе](https://doi.org/10.1016/j.physrep.2022.06.001)

### Если диск влияет на поле линии

Если колебания диска создают дополнительное поле через СВЧ-цепь, пишем $\widehat{\mathbf h}_\perp=\widehat{\mathbf h}_\perp^{(0)}+\mathcal K(\omega)\widehat{\mathbf u}$. Здесь $\widehat{\mathbf h}_\perp^{(0)}$ — поле от заданного сигнала генератора, а $\mathcal K(\omega)$ переводит колебание диска в поле, возвращаемое линией. После подстановки

$$
\bigl[-\mathrm i\omega D_\alpha-L+\gamma\mu_0\mathcal J\mathcal K(\omega)\bigr]
\widehat{\mathbf u}
=-\gamma\mu_0\mathcal J\widehat{\mathbf h}_\perp^{(0)} .
$$

Свободные моды связанной системы определяются из однородной версии этого уравнения при комплексной $\omega$. Теперь искомая частота может входить и в $\mathcal K(\omega)$. Для расчёта такого отклика требуются характеристики СВЧ-цепи. [Связанные магнитные и электромагнитные моды](https://www.sciencedirect.com/science/article/pii/S0370157322002460)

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
