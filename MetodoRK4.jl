using Plots, SpecialFunctions, ForwardDiff, LaTeXStrings, Latexify, Measures

ĵ(l,x) = x*sphericalbesselj(l,x)
n̂(l,x) = x*sphericalbessely(l,x)
dĵ(l,x) = ForwardDiff.derivative(y -> ĵ(l,y), x)
dn̂(l,x) = ForwardDiff.derivative(y -> n̂(l,y), x)

E0 = 12.65 #MeV

V₀ = 9.69 #0.8, 6, 3, Test = 9.69
λ = 0 #0.2, 0, -1.5
b = 0.5 #0.1, 0.1, 0.5
p = 1.5 #3, 2, 1.5
a = (0.22)^(-1/2)
Δ = 1e-4

sigma0 = a^2 * 10 * 10^(-5)

lim_inf = Δ
lim_sup = 43
N = 4000
h = (lim_sup-lim_inf)/N

lₘₐₓ = 20

E_eval = Array(LinRange(2*Δ/E0,30/E0,100))

r_eval = Array(LinRange(lim_inf,lim_sup,N))

V(r) = -V₀*exp(-r^2/a^2) + λ/(r^2+b^2)^(p/2)

α(l) = -V(0)/(4*(2*l+3))

ξ₀(l) = [Δ^(l+1)*(1+α(l)*Δ^2), Δ^l*((l+1)+(l+3)*α(l)*Δ^2)]

function f(ξ, r, l, k)

    u = ξ[1]
    v = ξ[2]
    Q(r) = k^2 + (l*(l+1))/(r^2) - V(r)
    du = v
    dv = -Q(r)*u

    return [du,dv]

end

function rk4(f, h, t, l, k)
    ξ = [ξ₀(l)]  

    for i in 1:length(t)-1
        k1 = h * f(ξ[end], t[i], l, k)
        k2 = h * f(ξ[end] .+ k1 ./ 2, t[i] + h / 2, l, k)
        k3 = h * f(ξ[end] .+ k2 ./ 2, t[i] + h / 2, l, k)
        k4 = h * f(ξ[end] .+ k3, t[i] + h, l, k)
        ξₙ₊₁ = ξ[end] .+ (k1 + 2k2 + 2k3 + k4) ./ 6
        push!(ξ, ξₙ₊₁)
    end

    return ξ
end

δ=zeros(length(E_eval),lₘₐₓ)

Threads.@threads for i in eachindex(E_eval)
    for j in 1:lₘₐₓ

        l = j-1
        k = sqrt(E_eval[i])

        sol = rk4(f, h, r_eval, l, k)

        u = [n[1] for n in sol]
        v = [n[2] for n in sol]

        A = u[end]*k*dĵ(l,k*lim_sup)-v[end]*ĵ(l,k*lim_sup)
        B = v[end]*n̂(l,k*lim_sup)-u[end]*k*dn̂(l,k*lim_sup)

        δ[i,j] = atan(A,B)

    end
end

σ = zeros(size(δ[:,1]))

for i in eachindex(σ)

    E = E_eval[i]
    
    sum = 0

    for j in 1:lₘₐₓ

        sum += (2*(j-1)+1)*(sin(δ[i,j]))^2

    end

    σ[i] = (4*π/E) * (sum)

end

δ₀ = copy(δ[:,1])

p1 = plot(E_eval .* E0, δ₀,
    xlabel=L"E",
    ylabel=L"\delta_0 \; \mathrm{(rad)}",
    title="Desplazamiento de fase s-wave",
    legend=false,
    lw=2)

p2 = plot(E_eval .* E0, (sin.(δ₀)).^2,
    xlabel=L"E",
    ylabel=L"\sin^2(\delta_0)",
    title="Resonancias s-wave",
    legend=false,
    lw=2,
    ylims=(-0.2,1.2),
    c = :red)

p3 = plot(E_eval .*E0, σ .* sigma0,
    xlabel=L"E (MeV)",
    ylabel=L"\sigma_{total} (barn)",
    title="Sección eficaz",
    legend=false,
    lw=2,
    c = :green,
    ylims = (0,10))


plt = plot(p1, p2, p3, layout = (3,1), size=(400,1200),
    bottom_margin=10mm,
    left_margin=10mm,
    plot_title = "C (mixed tail)",
    titlefont = 14,    # tamaño de fuente
    titleloc = :center)

plt = plot(p1, p2, p3, layout = (1,3), size=(1400,1200),left_margin=10mm)

savefig(plt, "resultado.png")


