"""Tests for polar coordinate operators on disk and annulus bases:
convert, trace, transpose, skew, interpolate, integrate, average,
radial/azimuthal component."""

using Test
using Dedalus
using LinearAlgebra: I

@testset "Polar Operators" begin

    Nphi_range = [8]
    Nr_range = [8]
    k_range = [0, 1]
    dealias_range = [1, 1.5]
    dtype_range = [Float64, ComplexF64]
    radius_disk = 1.5
    radii_annulus = (0.5, 3.0)

    # NumPy-style array helpers: tensor components are stacked along new
    # leading axes, and grid arrays are padded with leading singleton axes so
    # they broadcast against the component axes.
    stackcomp(cs...) = stack(collect(cs); dims = 1)
    padlead(a, n) = reshape(a, ntuple(_ -> 1, n)..., size(a)...)
    outer2(u, v) = reshape(u, 2, 1, size(u)[2:end]...) .* reshape(v, 1, 2, size(v)[2:end]...)
    unit_vectors(phi, r) = (
        stackcomp(-sin.(phi) .+ 0 .* r, cos.(phi) .+ 0 .* r),
        stackcomp(cos.(phi) .+ 0 .* r, sin.(phi) .+ 0 .* r),
    )

    # ---- Builder functions ----

    function build_disk(Nphi, Nr, k, dealias, T)
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        b = DiskBasis(
            c, (Nphi, Nr), T; radius = radius_disk, k = k,
            dealias = (dealias, dealias)
        )
        phi, r = local_grids(d, b, scales = dealias)
        x, y = cartesian(PolarCoordinates, phi, r)
        return c, d, b, phi, r, x, y
    end

    function build_annulus(Nphi, Nr, k, dealias, T)
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        b = AnnulusBasis(
            c, (Nphi, Nr), T; radii = radii_annulus, k = k,
            dealias = (dealias, dealias)
        )
        phi, r = local_grids(d, b, scales = dealias)
        x, y = cartesian(PolarCoordinates, phi, r)
        return c, d, b, phi, r, x, y
    end

    # ---- Rounding bounds ----

    # Annulus transforms act on g = (r / dR)^k f, so a rounding error of eps * max|g|
    # returns to f multiplied by (dR / r)^k. Disk transforms have no such factor.
    # Tests hold the 2-norm of a whole error array to the largest pointwise bound.
    rounding(b::DiskBasis, k, r, fg, r_out) = zero(r_out)
    rounding(b::AnnulusBasis, k, r, fg, r_out) =
        eps() * maximum(abs, (r ./ b.dR) .^ k .* fg) .* (b.dR ./ r_out) .^ k

    # The same error integrated over the domain
    integral_rounding(b::DiskBasis, r, fg) = 0.0
    function integral_rounding(b::AnnulusBasis, r, fg)
        r0, r1 = b.radii
        moment = b.k == 2 ? log(r1 / r0) : (r1^(2 - b.k) - r0^(2 - b.k)) / (2 - b.k)
        return eps() * maximum(abs, (r ./ b.dR) .^ b.k .* fg) * 2 * pi * b.dR^b.k * moment
    end

    # V. A. Markov: a second radial derivative amplifies an error in a degree-n
    # polynomial by at most n^2 (n^2 - 1) / 3 * (2 / width)^2.
    markov2(Nr) = (Nr - 1)^2 * ((Nr - 1)^2 - 1) / 3 * (2 / (radii_annulus[2] - radii_annulus[1]))^2

    # ---- Convert tests ----

    @testset "convert constant scalar $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        f = Field(d, dtype = T)
        f["g"] = 1
        g = evaluate(Convert(f, b))
        @test all(isapprox.(g["g"], f["g"]; atol = 1.0e-12))
    end

    @testset "convert scalar $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T layout=$layout" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            layout in ["c", "g"]
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. 3 * x^2 + 2 * y
        g = evaluate(laplacian(f, c))
        change_layout!(f, layout)
        change_layout!(g, layout)
        h = evaluate(f + g)
        @test isapprox(h["g"], f["g"] .+ g["g"], atol = 1.0e-10)
    end

    @testset "convert vector $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T layout=$layout" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            layout in ["c", "g"]
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        u = VectorField(d, c, bases = b)
        preset_scales!(u, dealias)
        ex, ey = unit_vectors(phi, r)
        u["g"] = padlead(@.(4 * x^3 + 3 * y^2), 1) .* ey
        v = evaluate(laplacian(u, c))
        change_layout!(u, layout)
        change_layout!(v, layout)
        w = evaluate(u + v)
        @test isapprox(w["g"], u["g"] .+ v["g"], atol = 1.0e-10)
    end

    @testset "convert scalar k=$k_in => $k_out $bname T=$T" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            (k_in, k_out) in [(0, 0), (0, 1), (0, 2), (1, 2), (1, 0), (2, 1)],
            T in dtype_range
        c, d, b, phi, r, x, y = basis_fn(16, 8, k_in, 1, T)
        b_out = basis_fn(16, 8, k_out, 1, T)[3]
        f = Field(d, bases = (b,), dtype = T)
        f["g"] = @. r^4 + 2 * r^2 * cos(2 * phi)
        fg = copy(f["g"])
        change_layout!(f, "c")
        if k_out < k_in
            @test_throws ArgumentError evaluate(Convert(f, b_out))
        else
            g = evaluate(Convert(f, b_out))
            @test g.domain.bases[1].k == k_out
            @test isapprox(g["g"], fg, atol = 1.0e-10)
        end
    end

    @testset "polar conversion rejects unsupported basis changes" begin
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, Float64)
        b_in = AnnulusBasis(c, (8, 8), Float64; radii = (0.5, 1.0), k = 0, alpha = (-0.5, -0.5))
        b_alpha = AnnulusBasis(c, (8, 8), Float64; radii = (0.5, 1.0), k = 0, alpha = (0.25, 0.5))
        f_alpha = Field(d; bases = (b_in,), dtype = Float64)
        f_alpha["g"] = 1.0
        @test_throws ArgumentError evaluate(Convert(f_alpha, b_alpha))
        change_layout!(f_alpha, "c")
        @test_throws ArgumentError evaluate(Convert(f_alpha, b_alpha))

        b_k1 = AnnulusBasis(c, (8, 8), Float64; radii = (0.5, 1.0), k = 1, alpha = (-0.5, -0.5))
        g_k1 = evaluate(Convert(f_alpha, b_k1))
        @test isapprox(g_k1["g"], ones(size(g_k1["g"])); atol = 1.0e-12)

        b_radii = AnnulusBasis(c, (8, 8), Float64; radii = (0.5, 2.0), k = 0, alpha = (-0.5, -0.5))
        b_shape = AnnulusBasis(c, (8, 10), Float64; radii = (0.5, 1.0), k = 0, alpha = (-0.5, -0.5))
        b_disk = DiskBasis(c, (8, 8), Float64; radius = 1.0, k = 0, alpha = -0.5)
        for b_bad in (b_radii, b_shape, b_disk)
            @test_throws ArgumentError evaluate(Convert(f_alpha, b_bad))
        end
        change_layout!(f_alpha, "g")
        for b_bad in (b_radii, b_shape, b_disk)
            @test_throws ArgumentError evaluate(Convert(f_alpha, b_bad))
        end
    end

    @testset "polar grid conversion preserves matching effective grids $bname T=$T" for
        (bname, ctor) in [("disk", DiskBasis), ("annulus", AnnulusBasis)], T in dtype_range
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        mkbasis(shape; dealias = (1.0, 1.0)) = ctor === DiskBasis ?
            ctor(c, shape, T; radius = 1.0, dealias = dealias) :
            ctor(c, shape, T; radii = (0.5, 1.0), dealias = dealias)

        b_in = mkbasis((16, 8); dealias = (1.5, 1.5))
        b_out = mkbasis((24, 12))
        _, r_in = local_grids(d, b_in; scales = (1.5, 1.5))
        _, r_out = local_grids(d, b_out)
        f = Field(d; bases = (b_in,), dtype = T)
        preset_scales!(f, (1.5, 1.5))
        f["g"] = 2 .+ r_in .^ 2
        g = evaluate(Convert(f, b_out))
        @test size(g["g"]) == (24, 12)
        @test isapprox(g["g"], repeat(T.(2 .+ r_out .^ 2), 24, 1); atol = 1.0e-12)
        change_layout!(f, "c")
        @test_throws ArgumentError evaluate(Convert(f, b_out))

        b_ax2 = mkbasis((2, 8))
        b_ax1 = mkbasis((1, 8))
        b_full = mkbasis((16, 8))
        _, r_ax = local_grids(d, b_ax2)
        f_ax = Field(d; bases = (b_ax2,), dtype = T)
        f_ax["g"] = 2 .+ r_ax .^ 2
        g_ax1 = evaluate(Convert(f_ax, b_ax1))
        @test size(g_ax1["g"]) == (1, 8)
        @test isapprox(g_ax1["g"], T.(2 .+ r_ax .^ 2); atol = 1.0e-12)
        g_full = evaluate(Convert(f_ax, b_full))
        @test size(g_full["g"]) == (16, 8)
        @test isapprox(g_full["g"], repeat(T.(2 .+ r_ax .^ 2), 16, 1); atol = 1.0e-12)

        b_bad_r = mkbasis((24, 10))
        change_layout!(f, "g")
        @test_throws ArgumentError evaluate(Convert(f, b_bad_r))
    end

    @testset "polar conversion matrix powers $bname" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)]
        b = basis_fn(16, 8, 0, 1, Float64)[3]
        m, s = 2, 1
        @test Matrix(Dedalus.conversion_matrix(b, m, s, 0)) == I
        # Squared truncations compose exactly on coefficients that leave the top modes empty.
        C2 = Dedalus.conversion_matrix(b, m, s, 2)
        coeffs = [collect(range(1.0, 2.0; length = size(C2, 2) - 2)); 0; 0]
        @test C2 * coeffs ≈ Dedalus.conversion_matrix(Dedalus.clone_with(b; k = 1), m, s, 1) *
            (Dedalus.conversion_matrix(b, m, s, 1) * coeffs)
        @test_throws ArgumentError Dedalus.conversion_matrix(b, m, s, -1)
    end

    @testset "annulus jacobi conversion powers" begin
        b = build_annulus(16, 8, 0, 1, Float64)[3]
        A0 = Dedalus.jacobi_conversion(b, 0, 0)
        @test Matrix(A0) == I
        coeffs = collect(range(1.0, 2.0; length = size(A0, 2)))
        @test A0 * coeffs == coeffs
        A1 = Dedalus.jacobi_conversion(b, 0, 1)
        @test !isapprox(A1 * coeffs, coeffs)
        low = [coeffs[1:(end - 2)]; 0; 0]
        @test Dedalus.jacobi_conversion(b, 0, 2) * low ≈
            Dedalus.jacobi_conversion(Dedalus.clone_with(b; k = 1), 0, 1) * (A1 * low)
        @test_throws ArgumentError Dedalus.jacobi_conversion(b, 0, -1)
    end

    # ---- Skew tests ----

    @testset "skew explicit $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T layout=$layout" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            layout in ["c", "g"]
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        f = VectorField(d, c, bases = b)
        fill_random!(f, layout = "g")
        low_pass_filter!(f, scales = 0.75)
        change_layout!(f, layout)
        g = evaluate(skew(f))
        @test isapprox(g["g"][1, :, :], f["g"][2, :, :], atol = 1.0e-12)
        @test isapprox(g["g"][2, :, :], -f["g"][1, :, :], atol = 1.0e-12)
    end

    @testset "skew implicit $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        f = VectorField(d, c, bases = b)
        fill_random!(f, layout = "g")
        low_pass_filter!(f, scales = 0.75)
        u = VectorField(d, c, bases = b)
        # Polar LBVP solvers are not implemented: https://github.com/SciML/Dedalus.jl/issues/27
        @test_throws "solver subsystems for DiskBasis/AnnulusBasis variables are not implemented" begin
            problem = LBVP([u], namespace = Dict("u" => u, "f" => f, "skew" => skew))
            add_equation!(problem, "skew(u) = skew(f)")
            solver = build_solver(problem)
            solve!(solver)
            change_scales!(u, dealias)
            change_scales!(f, dealias)
            isapprox(u["g"], f["g"], atol = 1.0e-10)
        end
    end

    # ---- Trace tests ----

    @testset "trace explicit tensor $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T layout=$layout" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            layout in ["c", "g"]
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        u = VectorField(d, c, bases = b)
        preset_scales!(u, dealias)
        ex, ey = unit_vectors(phi, r)
        u["g"] = padlead(@.(4 * x^3 + 3 * y^2), 1) .* ey
        T_field = evaluate(gradient(u, c))
        # Compute expected trace in grid space before layout change
        fg = T_field["g"][1, 1, :, :] .+ T_field["g"][2, 2, :, :]
        change_layout!(T_field, layout)
        f = evaluate(trace_op(T_field))
        @test isapprox(f["g"], fg, atol = 1.0e-10)
    end

    @testset "trace implicit tensor $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        g = Field(d, bases = (b,), dtype = T)
        fill_random!(g, layout = "g")
        low_pass_filter!(g, scales = 0.5)
        # Build identity tensor on radial basis
        rb = Dedalus.radial_basis(b)
        I_tensor = TensorField(d, (c, c), bases = rb)
        I_tensor["g"][1, 1, :, :] .= 1
        I_tensor["g"][2, 2, :, :] .= 1
        # Polar LBVP solvers are not implemented: https://github.com/SciML/Dedalus.jl/issues/27
        @test_throws "solver subsystems for DiskBasis/AnnulusBasis variables are not implemented" begin
            problem = LBVP([f])
            add_equation!(problem, (trace_op(I_tensor * f), 2 * g))
            solver = LinearBoundaryValueSolver(problem, matrix_coupling = [false, true])
            solve!(solver)
            isapprox(f["c"], g["c"], atol = 1.0e-10)
        end
    end

    # ---- Transpose tests ----

    @testset "transpose explicit $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T layout=$layout" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            layout in ["c", "g"]
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        f = TensorField(d, (c, c), bases = b)
        fill_random!(f, layout = "g")
        low_pass_filter!(f, scales = 0.75)
        change_layout!(f, layout)
        g = evaluate(transpose_components(f))
        # Check g[i,j,...] == f[j,i,...]
        for i in 1:2, j in 1:2
            @test isapprox(g["g"][i, j, :, :], f["g"][j, i, :, :], atol = 1.0e-12)
        end
    end

    @testset "transpose implicit $bname Nphi=$Nphi Nr=$Nr k=$k dealias=$dealias T=$T" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            Nphi in Nphi_range,
            Nr in Nr_range,
            k in k_range,
            dealias in dealias_range,
            T in dtype_range
        c, d, b, phi, r, x, y = basis_fn(Nphi, Nr, k, dealias, T)
        f = TensorField(d, (c, c), bases = b)
        fill_random!(f, layout = "g")
        low_pass_filter!(f, scales = 0.75)
        u = TensorField(d, (c, c), bases = b)
        # Polar LBVP solvers are not implemented: https://github.com/SciML/Dedalus.jl/issues/27
        @test_throws "solver subsystems for DiskBasis/AnnulusBasis variables are not implemented" begin
            problem = LBVP(
                [u], namespace = Dict(
                    "u" => u, "f" => f,
                    "trans" => transpose_components
                )
            )
            add_equation!(problem, "trans(u) = trans(f)")
            solver = build_solver(problem)
            solve!(solver)
            change_scales!(u, dealias)
            change_scales!(f, dealias)
            isapprox(u["g"], f["g"], atol = 1.0e-10)
        end
    end

    # ---- Product tests ----

    @testset "scalar product $bname dealias=$dealias T=$T" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            dealias in dealias_range,
            T in dtype_range
        c, d, b, phi, r, x, y = basis_fn(16, 10, 0, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        g = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        preset_scales!(g, dealias)
        f["g"] = @. x^2 + y
        g["g"] = @. 2 * x - y^2
        hg = @. (x^2 + y) * (2 * x - y^2)
        @test isapprox(evaluate(f * g)["g"], hg, atol = 1.0e-10)
        @test isapprox(evaluate(g * f)["g"], hg, atol = 1.0e-10)
    end

    # ---- Azimuthal average tests ----

    @testset "azimuthal average scalar $bname Nphi=16 Nr=10 k=$k dealias=$dealias T=$T" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in [0, 1, 2, 5],
            dealias in dealias_range,
            T in dtype_range
        c, d, b, phi, r, x, y = basis_fn(16, 10, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. r^2 + x
        hg = @. r^2
        # Forward and backward radial transforms are two Nr-term sums
        tol = max(1.0e-10, 2 * 10 * maximum(rounding(b, k, r, f["g"], r)))
        @test isapprox(evaluate(average(f, c.coords[1]))["g"], hg, atol = tol)
    end

    # ---- Integrate tests ----

    @testset "integrate scalar $bname Nphi=16 Nr=10 k=$k dealias=$dealias T=$T n=$n" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in [0, 1, 2, 5],
            dealias in dealias_range,
            T in dtype_range,
            n in [0, 1, 2]
        c, d, b, phi, r, x, y = basis_fn(16, 10, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. r^(2 * n)
        # Compute analytical result: integral of r^(2n) over disk/annulus
        if b isa DiskBasis
            r_inner, r_outer = 0.0, radius_disk
        else
            r_inner, r_outer = radii_annulus
        end
        hg = 2 * pi * (r_outer^(2 + 2 * n) - r_inner^(2 + 2 * n)) / (2 + 2 * n)
        area = pi * (r_outer^2 - r_inner^2)
        # Forward radial transform and quadrature are two Nr-term sums
        err = 2 * 10 * integral_rounding(b, r, f["g"])
        @test isapprox(only(evaluate(integrate(f, c))["g"]), hg, atol = max(1.0e-10, err))
        @test isapprox(only(evaluate(average(f, c))["g"]), hg / area, atol = max(1.0e-10, err / area))
    end

    # Exact integral of the m = 0 radial mode n of an annulus basis, and the
    # integral of a bound on its magnitude. The mode is Q_n(z(r)) (dR / r)^k,
    # with Q_n refit as a polynomial in r in BigFloat.
    function annulus_mode_integral(b, n)
        r0, r1 = big.(b.radii)
        rs = [b.radii[1] + (b.radii[2] - b.radii[1]) * (j + 0.5) / (n + 1) for j in 0:n]
        Q(z) = Dedalus.jacobi_polynomials(n + 1, b.alpha[1] + b.k, b.alpha[2] + b.k, z)[n + 1, :]
        a = [big(r)^j for r in rs, j in 0:n] \ big.(Q(2 .* rs ./ b.dR .- b.rho))
        moment(p) = p == -1 ? log(r1 / r0) : (r1^(p + 1) - r0^(p + 1)) / (p + 1)
        weight = 2 * big(pi) * big(b.dR)^b.k
        value = weight * sum(a[j + 1] * moment(j + 1 - b.k) for j in 0:n)
        scale = weight * moment(1 - b.k) * maximum(abs, Q(collect(range(-1, 1, length = 101))))
        return Float64(value), Float64(scale)
    end

    @testset "integrate annulus mode radii=($r_inner, 1.0) k=$k n=$n T=$T" for
        r_inner in [0.01, 0.1, 0.5],
            k in 0:5,
            n in 0:2,
            T in dtype_range
        c = PolarCoordinates("phi", "r")
        d = Distributor(c, T)
        b = AnnulusBasis(c, (8, 10), T; radii = (r_inner, 1.0), k = k)
        f = Field(d, bases = (b,), dtype = T)
        f["c"] = zeros(T, 8, 10)
        f["c"][1, n + 1] = 1
        hg, scale = annulus_mode_integral(b, n)
        area = pi * (1 - r_inner^2)
        @test isapprox(only(evaluate(integrate(f, c))["g"]), hg, atol = 1.0e-12 * scale)
        @test isapprox(only(evaluate(average(f, c))["g"]), hg / area, atol = 1.0e-12 * scale / area)
    end

    # ---- Interpolate azimuth tests (scalar) ----

    @testset "interpolate azimuth scalar $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T phi_i=$phi_i" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            phi_i in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. x^4 + 2 * y^4
        x_i, y_i = cartesian(PolarCoordinates, fill(phi_i, 1, 1), r)
        hg = @. x_i^4 + 2 * y_i^4
        @test isapprox(evaluate(interpolate(f; phi = phi_i))["g"], hg, atol = 1.0e-10)
    end

    # ---- Interpolate radius tests (scalar) ----

    @testset "interpolate radius scalar $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T r_i=$r_i" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            r_i in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. x^4 + 2 * y^4
        x_i, y_i = cartesian(PolarCoordinates, phi, fill(r_i, 1, 1))
        hg = @. x_i^4 + 2 * y_i^4
        @test isapprox(evaluate(interpolate(f; r = r_i))["g"], hg, atol = 1.0e-10)
    end

    # ---- Interpolate azimuth tests (vector) ----

    @testset "interpolate azimuth vector $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T phi_i=$phi_i" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            phi_i in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. x^4 + 2 * y^4
        u = gradient(f, c)
        # Expected gradient at the interpolation point
        phi_arr = fill(phi_i, 1, 1)
        x_i, y_i = cartesian(PolarCoordinates, phi_arr, r)
        ex, ey = unit_vectors(phi_arr, r)
        vg = padlead(4 .* x_i .^ 3, 1) .* ex .+ padlead(8 .* y_i .^ 3, 1) .* ey
        @test isapprox(evaluate(interpolate(u; phi = phi_i))["g"], vg, atol = 1.0e-10)
    end

    # ---- Interpolate radius tests (vector) ----

    @testset "interpolate radius vector $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T r_i=$r_i" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            r_i in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. x^4 + 2 * y^4
        u = gradient(f, c)
        # Expected gradient at the interpolation point
        r_arr = fill(r_i, 1, 1)
        x_i, y_i = cartesian(PolarCoordinates, phi, r_arr)
        ex, ey = unit_vectors(phi, r_arr)
        vg = padlead(4 .* x_i .^ 3, 1) .* ex .+ padlead(8 .* y_i .^ 3, 1) .* ey
        @test isapprox(evaluate(interpolate(u; r = r_i))["g"], vg, atol = 1.0e-10)
    end

    # ---- Interpolate azimuth tests (tensor) ----

    @testset "interpolate azimuth tensor $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T phi_i=$phi_i" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            phi_i in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. x^4 + 2 * y^4
        T_field = gradient(gradient(f, c), c)
        # Expected Hessian at the interpolation point
        phi_arr = fill(phi_i, 1, 1)
        x_i, y_i = cartesian(PolarCoordinates, phi_arr, r)
        ex, ey = unit_vectors(phi_arr, r)
        vg = padlead(12 .* x_i .^ 2, 2) .* outer2(ex, ex) .+ padlead(24 .* y_i .^ 2, 2) .* outer2(ey, ey)
        tol = max(1.0e-10, markov2(8) * maximum(rounding(b, k + 2, r, f["g"], r)))
        @test isapprox(evaluate(interpolate(T_field; phi = phi_i))["g"], vg, atol = tol)
    end

    # ---- Interpolate radius tests (tensor) ----

    @testset "interpolate radius tensor $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T r_i=$r_i" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            r_i in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        f = Field(d, bases = (b,), dtype = T)
        preset_scales!(f, dealias)
        f["g"] = @. x^4 + 2 * y^4
        T_field = gradient(gradient(f, c), c)
        # Expected Hessian at the interpolation point
        r_arr = fill(r_i, 1, 1)
        x_i, y_i = cartesian(PolarCoordinates, phi, r_arr)
        ex, ey = unit_vectors(phi, r_arr)
        vg = padlead(12 .* x_i .^ 2, 2) .* outer2(ex, ex) .+ padlead(24 .* y_i .^ 2, 2) .* outer2(ey, ey)
        tol = max(1.0e-10, markov2(8) * maximum(rounding(b, k + 2, r, f["g"], r_arr)))
        @test isapprox(evaluate(interpolate(T_field; r = r_i))["g"], vg, atol = tol)
    end

    # ---- Interpolate at a point (both coordinates) ----

    @testset "interpolate point $bname T=$T phi_i=$phi_i r_i=$r_i" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            T in dtype_range,
            (phi_i, r_i) in [(0.5, 1.0), (2.0, 0.75)]
        c, d, b, phi, r, x, y = basis_fn(16, 8, 0, 1, T)
        f = Field(d, bases = (b,), dtype = T)
        f["g"] = @. x^4 + 2 * y^4
        u = gradient(f, c)
        x_i, y_i = r_i * cos(phi_i), r_i * sin(phi_i)
        hg = x_i^4 + 2 * y_i^4
        ex, ey = unit_vectors(fill(phi_i, 1, 1), fill(r_i, 1, 1))
        vg = 4 * x_i^3 .* ex .+ 8 * y_i^3 .* ey
        @test isapprox(only(evaluate(interpolate(f; phi = phi_i, r = r_i))["g"]), hg, atol = 1.0e-10)
        @test isapprox(only(evaluate(interpolate(f; r = r_i, phi = phi_i))["g"]), hg, atol = 1.0e-10)
        @test isapprox(only(evaluate(f(phi = phi_i, r = r_i))["g"]), hg, atol = 1.0e-10)
        @test isapprox(evaluate(interpolate(u; phi = phi_i, r = r_i))["g"], vg, atol = 1.0e-10)
        @test isapprox(evaluate(interpolate(u; r = r_i, phi = phi_i))["g"], vg, atol = 1.0e-10)
        @test_throws ArgumentError Interpolate(Interpolate(f, c.coords[1], phi_i), c.coords[2], r_i)
    end

    # ---- Radial component tests (vector) ----

    @testset "radial component vector $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T radius=$radius" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            radius in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        cp = cos.(phi)
        sp = sin.(phi)
        u = VectorField(d, c, bases = b, dtype = T)
        preset_scales!(u, dealias)
        ex, ey = unit_vectors(phi, r)
        u["g"] = padlead(@.(x^2 * y - 2 * x * y^5), 1) .* ex .+
            padlead(@.(x^2 * y + 7 * x^3 * y^2), 1) .* ey
        vg = @. (radius^3 * cp^2 * sp - 2 * radius^6 * cp * sp^5) * cp +
            (radius^3 * cp^2 * sp + 7 * radius^5 * cp^3 * sp^2) * sp
        @test isapprox(evaluate(radial_component(interpolate(u; r = radius)))["g"], vg, atol = 1.0e-10)
    end

    # ---- Radial component tests (tensor) ----

    @testset "radial component tensor $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T radius=$radius" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            radius in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        cp = cos.(phi)
        sp = sin.(phi)
        T_field = TensorField(d, (c, c), bases = b, dtype = T)
        preset_scales!(T_field, dealias)
        ex, ey = unit_vectors(phi, r)
        T_field["g"] = padlead(@.(3 * x^2 + y), 2) .* outer2(ex, ex) .+
            padlead(y .^ 3, 2) .* outer2(ex, ey) .+
            padlead(@.(x^2 * y^2), 2) .* outer2(ey, ex) .+
            padlead(@.(y^5 - 2 * x * y), 2) .* outer2(ey, ey)
        # Unit vectors at the azimuthal grid points, for the expected values
        ex, ey = unit_vectors(phi, 0)
        Ag = padlead(@.((3 * radius^2 * cp^2 + radius * sp) * cp), 1) .* ex .+
            padlead(@.(radius^3 * sp^3 * cp), 1) .* ey .+
            padlead(@.(radius^4 * cp^2 * sp^2 * sp), 1) .* ex .+
            padlead(@.((radius^5 * sp^5 - 2 * radius^2 * cp * sp) * sp), 1) .* ey
        @test isapprox(evaluate(radial_component(interpolate(T_field; r = radius)))["g"], Ag, atol = 1.0e-10)
    end

    # ---- Azimuthal component tests (vector) ----

    @testset "azimuthal component vector $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T radius=$radius" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            radius in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        cp = cos.(phi)
        sp = sin.(phi)
        u = VectorField(d, c, bases = b, dtype = T)
        preset_scales!(u, dealias)
        ex, ey = unit_vectors(phi, r)
        u["g"] = padlead(@.(x^2 * y - 2 * x * y^5), 1) .* ex .+
            padlead(@.(x^2 * y + 7 * x^3 * y^2), 1) .* ey
        vg = @. (radius^3 * cp^2 * sp - 2 * radius^6 * cp * sp^5) * (-sp) +
            (radius^3 * cp^2 * sp + 7 * radius^5 * cp^3 * sp^2) * cp
        @test isapprox(evaluate(azimuthal_component(interpolate(u; r = radius)))["g"], vg, atol = 1.0e-10)
    end

    # ---- Azimuthal component tests (tensor) ----

    @testset "azimuthal component tensor $bname Nphi=16 Nr=8 k=$k dealias=$dealias T=$T radius=$radius" for
        (bname, basis_fn) in [("disk", build_disk), ("annulus", build_annulus)],
            k in k_range,
            dealias in dealias_range,
            T in dtype_range,
            radius in [0.5, 1.0, 1.5]
        c, d, b, phi, r, x, y = basis_fn(16, 8, k, dealias, T)
        cp = cos.(phi)
        sp = sin.(phi)
        T_field = TensorField(d, (c, c), bases = b, dtype = T)
        preset_scales!(T_field, dealias)
        ex, ey = unit_vectors(phi, r)
        T_field["g"] = padlead(@.(3 * x^2 + y), 2) .* outer2(ex, ex) .+
            padlead(y .^ 3, 2) .* outer2(ex, ey) .+
            padlead(@.(x^2 * y^2), 2) .* outer2(ey, ex) .+
            padlead(@.(y^5 - 2 * x * y), 2) .* outer2(ey, ey)
        # Unit vectors at the azimuthal grid points, for the expected values
        ex, ey = unit_vectors(phi, 0)
        Ag = padlead(@.((3 * radius^2 * cp^2 + radius * sp) * (-sp)), 1) .* ex .+
            padlead(@.(radius^3 * sp^3 * (-sp)), 1) .* ey .+
            padlead(@.(radius^4 * cp^2 * sp^2 * cp), 1) .* ex .+
            padlead(@.((radius^5 * sp^5 - 2 * radius^2 * cp * sp) * cp), 1) .* ey
        @test isapprox(evaluate(azimuthal_component(interpolate(T_field; r = radius)))["g"], Ag, atol = 1.0e-10)
    end

end
