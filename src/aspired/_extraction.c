#define PY_SSIZE_T_CLEAN
#include <Python.h>

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------------------
 * Helpers for fast zero-copy access to contiguous 1-D NumPy arrays
 * ------------------------------------------------------------------------- */

static PyArrayObject *
as_1d_double_array(PyObject *obj, const double **out_ptr, npy_intp *out_len)
{
    PyArrayObject *arr = NULL;
    if (PyArray_Check(obj)) {
        PyArrayObject *in = (PyArrayObject *)obj;
        if (PyArray_TYPE(in) == NPY_DOUBLE && PyArray_IS_C_CONTIGUOUS(in)) {
            Py_INCREF(in);
            arr = in;
        }
    }
    if (arr == NULL) {
        arr = (PyArrayObject *)PyArray_FROM_OTF(
            obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED
        );
        if (arr == NULL) {
            return NULL;
        }
    }
    *out_ptr = (const double *)PyArray_DATA(arr);
    *out_len = PyArray_SIZE(arr);
    return arr;
}

static PyArrayObject *
as_optional_1d_bool_array(
    PyObject *obj,
    const npy_bool **out_ptr,
    npy_intp *out_len,
    int *err_flag
)
{
    *err_flag = 0;
    *out_ptr = NULL;
    *out_len = 0;
    if (obj == NULL || obj == Py_None) {
        return NULL;
    }

    PyArrayObject *arr = NULL;
    if (PyArray_Check(obj)) {
        PyArrayObject *in = (PyArrayObject *)obj;
        if (PyArray_TYPE(in) == NPY_BOOL && PyArray_IS_C_CONTIGUOUS(in)) {
            Py_INCREF(in);
            arr = in;
        }
    }
    if (arr == NULL) {
        arr = (PyArrayObject *)PyArray_FROM_OTF(
            obj, NPY_BOOL, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED
        );
        if (arr == NULL) {
            *err_flag = 1;
            return NULL;
        }
    }
    *out_ptr = (const npy_bool *)PyArray_DATA(arr);
    *out_len = PyArray_SIZE(arr);
    return arr;
}

/* -------------------------------------------------------------------------
 * 1. tophat_extraction
 * ------------------------------------------------------------------------- */

static void
tophat_weighted_sum_c(
    const double *arr,
    const npy_bool *bad,
    npy_intp n,
    double pix_frac,
    double *out_total,
    npy_intp *out_n_invalid
)
{
    if (n <= 0) {
        *out_total = 0.0;
        *out_n_invalid = 0;
        return;
    }

    if (n == 1) {
        double v0 = arr[0];
        if (!isfinite(v0) || (bad != NULL && bad[0] != 0)) {
            *out_total = 0.0;
            *out_n_invalid = 1;
        } else {
            *out_total = v0;
            *out_n_invalid = 0;
        }
        return;
    }

    double total = 0.0;
    npy_intp n_inv = 0;
    npy_intp k;

    /* Lower boundary pixel (weight 1 - pix_frac) */
    double v0 = arr[0];
    if (!isfinite(v0) || (bad != NULL && bad[0] != 0)) {
        n_inv++;
    } else {
        total += (1.0 - pix_frac) * v0;
    }

    /* Interior pixels (weight 1.0) */
    if (bad == NULL) {
        for (k = 1; k < n - 1; ++k) {
            double vk = arr[k];
            if (isfinite(vk)) {
                total += vk;
            } else {
                n_inv++;
            }
        }
    } else {
        for (k = 1; k < n - 1; ++k) {
            double vk = arr[k];
            if (!bad[k] && isfinite(vk)) {
                total += vk;
            } else {
                n_inv++;
            }
        }
    }

    /* Upper boundary pixel (weight pix_frac) */
    double vn = arr[n - 1];
    if (!isfinite(vn) || (bad != NULL && bad[n - 1] != 0)) {
        n_inv++;
    } else {
        total += pix_frac * vn;
    }

    *out_total = total;
    *out_n_invalid = n_inv;
}

static PyObject *
py_tophat_extraction(PyObject *self, PyObject *args, PyObject *kwds)
{
    (void)self;
    static char *kwlist[] = {
        "source_slice",
        "sky_source_slice",
        "var_sky",
        "pix_frac",
        "gain",
        "sky_width_dn",
        "sky_width_up",
        "width_dn",
        "width_up",
        "source_bad_mask",
        "sky_source_bad_mask",
        NULL
    };

    PyObject *src_obj = NULL;
    PyObject *sky_obj = NULL;
    double var_sky = 0.0;
    double pix_frac = 0.0;
    double gain = 1.0;
    double sky_width_dn = 0.0;
    double sky_width_up = 0.0;
    double width_dn = 0.0;
    double width_up = 0.0;
    PyObject *src_mask_obj = Py_None;
    PyObject *sky_mask_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OOddddddd|OO", kwlist,
            &src_obj, &sky_obj, &var_sky, &pix_frac, &gain,
            &sky_width_dn, &sky_width_up, &width_dn, &width_up,
            &src_mask_obj, &sky_mask_obj
        )) {
        return NULL;
    }

    PyArrayObject *src_arr = NULL;
    PyArrayObject *sky_arr = NULL;
    PyArrayObject *src_mask_arr = NULL;
    PyArrayObject *sky_mask_arr = NULL;
    PyObject *result = NULL;

    const double *src_ptr = NULL;
    const double *sky_ptr = NULL;
    const npy_bool *src_mask_ptr = NULL;
    const npy_bool *sky_mask_ptr = NULL;
    npy_intp n_src = 0, n_sky = 0, n_src_mask = 0, n_sky_mask = 0;
    int err = 0;

    src_arr = as_1d_double_array(src_obj, &src_ptr, &n_src);
    if (src_arr == NULL) {
        goto cleanup;
    }
    sky_arr = as_1d_double_array(sky_obj, &sky_ptr, &n_sky);
    if (sky_arr == NULL) {
        goto cleanup;
    }
    src_mask_arr = as_optional_1d_bool_array(
        src_mask_obj, &src_mask_ptr, &n_src_mask, &err
    );
    if (err) {
        goto cleanup;
    }
    sky_mask_arr = as_optional_1d_bool_array(
        sky_mask_obj, &sky_mask_ptr, &n_sky_mask, &err
    );
    if (err) {
        goto cleanup;
    }

    if (src_mask_ptr != NULL && n_src_mask != n_src) {
        PyErr_Format(
            PyExc_ValueError,
            "Mask length (%zd) must match slice length (%zd).",
            (Py_ssize_t)n_src_mask, (Py_ssize_t)n_src
        );
        goto cleanup;
    }
    if (sky_mask_ptr != NULL && n_sky_mask != n_sky) {
        PyErr_Format(
            PyExc_ValueError,
            "Mask length (%zd) must match slice length (%zd).",
            (Py_ssize_t)n_sky_mask, (Py_ssize_t)n_sky
        );
        goto cleanup;
    }

    double source_plus_sky = 0.0;
    double sky = 0.0;
    npy_intp n_inv_src = 0;
    npy_intp n_inv_sky = 0;

    tophat_weighted_sum_c(
        src_ptr, src_mask_ptr, n_src, pix_frac, &source_plus_sky, &n_inv_src
    );
    tophat_weighted_sum_c(
        sky_ptr, sky_mask_ptr, n_sky, pix_frac, &sky, &n_inv_sky
    );

    double nB = sky_width_dn + sky_width_up - (double)n_inv_sky;
    if (nB <= 0.0) {
        nB = 1.0;
    }
    double nA = width_dn + width_up - (double)n_inv_src;
    if (nA <= 0.0) {
        nA = 1.0;
    }

    double signal = source_plus_sky - sky;
    double term = (isfinite(gain) && gain > 0.0) ? (signal / gain) : 0.0;
    double bg_term = isfinite(var_sky) ? ((nA + (nA * nA) / nB) * var_sky) : 0.0;
    double total_var = term + bg_term;
    if (!(total_var > 0.0)) {
        total_var = 0.0;
    }
    double noise = sqrt(total_var);

    result = Py_BuildValue("(ddO)", signal, noise, Py_False);

cleanup:
    Py_XDECREF(src_arr);
    Py_XDECREF(sky_arr);
    Py_XDECREF(src_mask_arr);
    Py_XDECREF(sky_mask_arr);
    return result;
}

/* -------------------------------------------------------------------------
 * 2. optimal_extraction_horne86
 * ------------------------------------------------------------------------- */

#define HORNE_STACK_MAX 256

static PyObject *
py_optimal_extraction_horne86(PyObject *self, PyObject *args, PyObject *kwds)
{
    (void)self;
    static char *kwlist[] = {
        "source_slice",
        "sky",
        "profile",
        "tol",
        "max_iter",
        "gain",
        "readnoise",
        "cosmicray_sigma",
        "forced",
        "variances",
        "bad_mask",
        NULL
    };

    PyObject *src_obj = NULL;
    PyObject *sky_obj = NULL;
    PyObject *prof_obj = Py_None;
    double tol = 1e-6;
    Py_ssize_t max_iter = 99;
    double gain = 1.0;
    double readnoise = 0.0;
    double cosmicray_sigma = 5.0;
    int forced = 0;
    PyObject *var_obj = Py_None;
    PyObject *bad_obj = Py_None;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OO|OdndddpOO", kwlist,
            &src_obj, &sky_obj, &prof_obj, &tol, &max_iter,
            &gain, &readnoise, &cosmicray_sigma, &forced,
            &var_obj, &bad_obj
        )) {
        return NULL;
    }

    PyArrayObject *src_arr = NULL;
    PyArrayObject *sky_arr = NULL;
    PyArrayObject *prof_arr = NULL;
    PyArrayObject *var_in_arr = NULL;
    PyArrayObject *bad_arr = NULL;
    PyArrayObject *var_f_arr = NULL;
    PyObject *result = NULL;

    double f_stack[HORNE_STACK_MAX];
    unsigned char mask_stack[HORNE_STACK_MAX];
    double *f_buf = f_stack;
    unsigned char *mask_buf = mask_stack;

    const double *src = NULL;
    const double *sky = NULL;
    const double *P = NULL;
    const double *var_in = NULL;
    const npy_bool *bad = NULL;
    npy_intp n = 0, n_sky = 0, n_prof = 0, n_var = 0, n_bad = 0;
    int err = 0;
    npy_intp k;

    src_arr = as_1d_double_array(src_obj, &src, &n);
    if (src_arr == NULL) {
        goto cleanup;
    }
    sky_arr = as_1d_double_array(sky_obj, &sky, &n_sky);
    if (sky_arr == NULL) {
        goto cleanup;
    }
    if (n_sky != n) {
        PyErr_Format(
            PyExc_ValueError,
            "sky length (%zd) must match source_slice length (%zd).",
            (Py_ssize_t)n_sky, (Py_ssize_t)n
        );
        goto cleanup;
    }

    if (prof_obj == Py_None) {
        npy_intp dims[1] = { n };
        prof_arr = (PyArrayObject *)PyArray_EMPTY(1, dims, NPY_DOUBLE, 0);
        if (prof_arr == NULL) {
            goto cleanup;
        }
        double *p_data = (double *)PyArray_DATA(prof_arr);
        double inv_n = n > 0 ? (1.0 / (double)n) : 0.0;
        for (k = 0; k < n; ++k) {
            p_data[k] = inv_n;
        }
        P = p_data;
    } else {
        prof_arr = as_1d_double_array(prof_obj, &P, &n_prof);
        if (prof_arr == NULL) {
            goto cleanup;
        }
        if (n_prof != n) {
            PyErr_Format(
                PyExc_ValueError,
                "profile length (%zd) must match source_slice length (%zd).",
                (Py_ssize_t)n_prof, (Py_ssize_t)n
            );
            goto cleanup;
        }
        /* Ensure returned P is strictly 1-D */
        if (PyArray_NDIM(prof_arr) != 1) {
            npy_intp dims[1] = { n };
            PyArrayObject *flat = (PyArrayObject *)PyArray_EMPTY(
                1, dims, NPY_DOUBLE, 0
            );
            if (flat == NULL) {
                goto cleanup;
            }
            if (n > 0) {
                memcpy(PyArray_DATA(flat), P, (size_t)n * sizeof(double));
            }
            Py_DECREF(prof_arr);
            prof_arr = flat;
            P = (const double *)PyArray_DATA(prof_arr);
        }
    }

    if (forced) {
        if (var_obj == Py_None) {
            PyErr_SetString(
                PyExc_ValueError,
                "variances must be provided when forced=True."
            );
            goto cleanup;
        }
        var_in_arr = as_1d_double_array(var_obj, &var_in, &n_var);
        if (var_in_arr == NULL) {
            goto cleanup;
        }
        if (n_var != n) {
            PyErr_Format(
                PyExc_ValueError,
                "variances length (%zd) must match source_slice length (%zd).",
                (Py_ssize_t)n_var, (Py_ssize_t)n
            );
            goto cleanup;
        }
    } else {
        if (!isfinite(gain) || gain <= 0.0) {
            PyErr_SetString(
                PyExc_ValueError, "gain must be positive and finite."
            );
            goto cleanup;
        }
    }

    bad_arr = as_optional_1d_bool_array(bad_obj, &bad, &n_bad, &err);
    if (err) {
        goto cleanup;
    }
    if (bad != NULL && n_bad != n) {
        PyErr_Format(
            PyExc_ValueError,
            "bad_mask length (%zd) must match source_slice length (%zd).",
            (Py_ssize_t)n_bad, (Py_ssize_t)n
        );
        goto cleanup;
    }

    /* Output variance array */
    {
        npy_intp dims[1] = { n };
        var_f_arr = (PyArrayObject *)PyArray_EMPTY(1, dims, NPY_DOUBLE, 0);
        if (var_f_arr == NULL) {
            goto cleanup;
        }
    }
    double *var_f = (double *)PyArray_DATA(var_f_arr);

    if (n > HORNE_STACK_MAX) {
        f_buf = (double *)malloc((size_t)n * sizeof(double));
        mask_buf = (unsigned char *)malloc((size_t)n * sizeof(unsigned char));
        if (f_buf == NULL || mask_buf == NULL) {
            PyErr_NoMemory();
            goto cleanup;
        }
    }

    double rn2 = readnoise * readnoise;
    double inv_gain = (isfinite(gain) && gain > 0.0) ? (1.0 / gain) : 0.0;
    double cr_sigma2 = (cosmicray_sigma > 0.0)
        ? (cosmicray_sigma * cosmicray_sigma)
        : 0.0;

    npy_intp n_valid_init = 0;
    double f1 = 0.0;
    double v1 = 0.0;

    for (k = 0; k < n; ++k) {
        double sk = src[k];
        double bk = sky[k];
        double pk = P[k];
        double vk = forced ? var_in[k] : (rn2 + fabs(sk) * inv_gain);
        var_f[k] = vk;
        f_buf[k] = sk - bk;

        int ok = isfinite(sk) && isfinite(bk) && isfinite(pk);
        if (ok && bad != NULL && bad[k] != 0) {
            ok = 0;
        }
        if (ok && forced && (!isfinite(vk) || vk <= 0.0)) {
            ok = 0;
        }
        mask_buf[k] = (unsigned char)ok;
        if (ok) {
            n_valid_init++;
            f1 += f_buf[k];
            v1 += vk;
        }
    }

    if (n == 0 || n_valid_init == 0) {
        result = Py_BuildValue(
            "(ddOOO)", 0.0, 0.0, Py_False, prof_arr, var_f_arr
        );
        goto cleanup;
    }

    if (max_iter <= 0) {
        double noise0 = sqrt(v1 > 0.0 ? v1 : 0.0);
        result = Py_BuildValue(
            "(ddOOO)", f1, noise0, Py_False, prof_arr, var_f_arr
        );
        goto cleanup;
    }

    Py_ssize_t iter = 0;
    int is_optimal = 1;

    while (1) {
        double f0 = f1;
        double v0 = v1;

        /* Step 6: revise variance estimates */
        if (!forced) {
            for (k = 0; k < n; ++k) {
                var_f[k] = rn2 + fabs(P[k] * f0 + sky[k]) * inv_gain;
            }
        }

        /* Step 7: cosmic-ray mask (start after 2nd iteration, persistent) */
        int masked_this_iter = 0;
        if (iter > 1 && !forced && cr_sigma2 > 0.0) {
            npy_intp worst_k = -1;
            double worst_chi2 = cr_sigma2;
            for (k = 0; k < n; ++k) {
                if (mask_buf[k]) {
                    double vk = var_f[k];
                    if (isfinite(vk) && vk > 0.0) {
                        double resid = f_buf[k] - P[k] * f0;
                        double chi2 = (resid * resid) / vk;
                        if (chi2 > worst_chi2) {
                            worst_chi2 = chi2;
                            worst_k = k;
                        }
                    }
                }
            }
            if (worst_k >= 0) {
                mask_buf[worst_k] = 0;
                masked_this_iter = 1;
            }
        }

        /* Step 8: extract optimal signal and variance */
        double denom = 0.0;
        double num = 0.0;
        double p_sum = 0.0;
        npy_intp valid_cnt = 0;
        npy_intp masked_alive = 0;
        int all_zero_var_and_f = 1;

        for (k = 0; k < n; ++k) {
            if (!mask_buf[k]) {
                continue;
            }
            masked_alive++;
            double vk = var_f[k];
            if (isfinite(vk) && vk > 0.0) {
                valid_cnt++;
                double pk = P[k];
                double inv_v = 1.0 / vk;
                double p_inv_v = pk * inv_v;
                denom += p_inv_v * pk;
                num += p_inv_v * f_buf[k];
                p_sum += pk;
            } else {
                if (vk != 0.0 || f_buf[k] != 0.0) {
                    all_zero_var_and_f = 0;
                }
            }
        }

        if (valid_cnt == 0) {
            if (!forced && rn2 == 0.0 && masked_alive > 0 && all_zero_var_and_f) {
                f1 = 0.0;
                v1 = 0.0;
                is_optimal = 1;
            } else {
                f1 = 0.0;
                v1 = 0.0;
                is_optimal = 0;
            }
            break;
        }

        if (!isfinite(denom) || denom <= 0.0) {
            f1 = 0.0;
            v1 = 0.0;
            is_optimal = 0;
            break;
        }

        f1 = num / denom;
        v1 = p_sum / denom;

        double f_diff;
        if (f1 == f0) {
            f_diff = 0.0;
        } else if (f0 != 0.0) {
            f_diff = fabs((f1 - f0) / f0);
        } else {
            f_diff = HUGE_VAL;
        }

        double v_diff;
        if (v1 == v0) {
            v_diff = 0.0;
        } else if (v0 != 0.0) {
            v_diff = fabs((v1 - v0) / v0);
        } else {
            v_diff = HUGE_VAL;
        }

        iter++;

        int within_tol = (f_diff <= tol) && (v_diff <= tol) && !masked_this_iter;
        int cr_checked = forced || (cr_sigma2 <= 0.0) || (iter > 2);
        if (within_tol && cr_checked) {
            break;
        }

        if (iter >= max_iter) {
            if (!within_tol) {
                is_optimal = 0;
            }
            break;
        }
    }

    {
        double noise = sqrt(v1 > 0.0 ? v1 : 0.0);
        result = Py_BuildValue(
            "(ddOOO)",
            f1,
            noise,
            is_optimal ? Py_True : Py_False,
            prof_arr,
            var_f_arr
        );
    }

cleanup:
    if (f_buf != f_stack) {
        free(f_buf);
    }
    if (mask_buf != mask_stack) {
        free(mask_buf);
    }
    Py_XDECREF(src_arr);
    Py_XDECREF(sky_arr);
    Py_XDECREF(prof_arr);
    Py_XDECREF(var_in_arr);
    Py_XDECREF(bad_arr);
    Py_XDECREF(var_f_arr);
    return result;
}

/* -------------------------------------------------------------------------
 * 3. optimal_extraction_marsh89 helpers
 * ------------------------------------------------------------------------- */

typedef struct {
    double chi2;
    npy_intp col;
} OutlierEntry;

static int
cmp_outlier_desc(const void *a, const void *b)
{
    const OutlierEntry *ea = (const OutlierEntry *)a;
    const OutlierEntry *eb = (const OutlierEntry *)b;
    if (ea->chi2 < eb->chi2) {
        return 1;
    }
    if (ea->chi2 > eb->chi2) {
        return -1;
    }
    if (ea->col < eb->col) {
        return -1;
    }
    if (ea->col > eb->col) {
        return 1;
    }
    return 0;
}

/* Nearest-good-neighbor interpolation for a single bad pixel (j0, i0)
 * when computing initial boxcar spectrum (spectrum=None). */
static double
interp_nearest_good_pixel(
    const double *sky_sub,
    const unsigned char *good,
    npy_intp n_spec,
    npy_intp n_spat,
    npy_intp j0,
    npy_intp i0,
    npy_intp n_nearest
)
{
    npy_intp max_rad = n_spec > n_spat ? n_spec : n_spat;
    npy_intp rad;

    for (rad = 1; rad <= max_rad; ++rad) {
        npy_intp jmin = j0 - rad;
        npy_intp jmax = j0 + rad;
        npy_intp imin = i0 - rad;
        npy_intp imax = i0 + rad;
        if (jmin < 0) jmin = 0;
        if (jmax >= n_spec) jmax = n_spec - 1;
        if (imin < 0) imin = 0;
        if (imax >= n_spat) imax = n_spat - 1;

        npy_intp count = 0;
        npy_intp jj, ii;
        for (jj = jmin; jj <= jmax; ++jj) {
            const unsigned char *g_row = &good[jj * n_spat];
            for (ii = imin; ii <= imax; ++ii) {
                if (g_row[ii]) {
                    count++;
                }
            }
        }
        if (count < n_nearest && rad < max_rad) {
            continue;
        }
        if (count == 0) {
            return 0.0;
        }

        /* Collect (dist2, val) for good neighbors in box */
        npy_intp *d2_arr = (npy_intp *)malloc((size_t)count * sizeof(npy_intp));
        double *v_arr = (double *)malloc((size_t)count * sizeof(double));
        if (d2_arr == NULL || v_arr == NULL) {
            free(d2_arr);
            free(v_arr);
            return 0.0;
        }
        npy_intp idx = 0;
        for (jj = jmin; jj <= jmax; ++jj) {
            npy_intp dj = jj - j0;
            const unsigned char *g_row = &good[jj * n_spat];
            const double *s_row = &sky_sub[jj * n_spat];
            for (ii = imin; ii <= imax; ++ii) {
                if (g_row[ii]) {
                    npy_intp di = ii - i0;
                    d2_arr[idx] = dj * dj + di * di;
                    v_arr[idx] = s_row[ii];
                    idx++;
                }
            }
        }

        /* Find the n_nearest-th smallest squared distance (simple selection,
         * count is tiny — typically <= 36 for rad <= 2). */
        npy_intp k_take = n_nearest < count ? n_nearest : count;
        /* Insertion sort first k_take or full small array */
        npy_intp a, b;
        for (a = 1; a < count; ++a) {
            npy_intp key_d = d2_arr[a];
            double key_v = v_arr[a];
            b = a - 1;
            while (b >= 0 && d2_arr[b] > key_d) {
                d2_arr[b + 1] = d2_arr[b];
                v_arr[b + 1] = v_arr[b];
                b--;
            }
            d2_arr[b + 1] = key_d;
            v_arr[b + 1] = key_v;
        }

        /* Include all ties at the cutoff distance */
        npy_intp cutoff_d2 = d2_arr[k_take - 1];
        double sum_v = 0.0;
        npy_intp denom = 0;
        for (a = 0; a < count; ++a) {
            if (d2_arr[a] <= cutoff_d2) {
                sum_v += v_arr[a];
                denom++;
            } else {
                break;
            }
        }
        free(d2_arr);
        free(v_arr);
        return denom > 0 ? (sum_v / (double)denom) : 0.0;
    }
    return 0.0;
}

/* Cyclic Jacobi symmetric eigendecomposition pseudoinverse fallback
 * for rank-deficient / ill-conditioned PSD matrix A (m x m). */
static int
jacobi_psd_pinv_solve(
    const double *A,
    const double *rhs,
    double *z,
    npy_intp m,
    double rcond
)
{
    size_t m2 = (size_t)m * (size_t)m;
    double *S = (double *)malloc(m2 * sizeof(double));
    double *V = (double *)calloc(m2, sizeof(double));
    if (S == NULL || V == NULL) {
        free(S);
        free(V);
        return -1;
    }
    memcpy(S, A, m2 * sizeof(double));

    npy_intp i, p, q, r;
    for (i = 0; i < m; ++i) {
        V[i * m + i] = 1.0;
    }

    const int max_sweeps = 60;
    int sweep;
    for (sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_sum = 0.0;
        for (p = 0; p < m - 1; ++p) {
            const double *sp = &S[p * m];
            for (q = p + 1; q < m; ++q) {
                off_sum += fabs(sp[q]);
            }
        }
        if (off_sum <= 1e-15 * (double)m) {
            break;
        }

        double thresh = (sweep < 4)
            ? (0.2 * off_sum / (double)(m * m))
            : 0.0;

        for (p = 0; p < m - 1; ++p) {
            for (q = p + 1; q < m; ++q) {
                double spq = S[p * m + q];
                double apq = fabs(spq);
                double g = 100.0 * apq;
                if (sweep > 4
                    && (fabs(S[p * m + p]) + g == fabs(S[p * m + p]))
                    && (fabs(S[q * m + q]) + g == fabs(S[q * m + q]))) {
                    S[p * m + q] = 0.0;
                    S[q * m + p] = 0.0;
                } else if (apq > thresh) {
                    double h = S[q * m + q] - S[p * m + p];
                    double t;
                    if (fabs(h) + g == fabs(h)) {
                        t = spq / h;
                    } else {
                        double theta = 0.5 * h / spq;
                        t = 1.0 / (fabs(theta) + sqrt(1.0 + theta * theta));
                        if (theta < 0.0) {
                            t = -t;
                        }
                    }
                    double c = 1.0 / sqrt(1.0 + t * t);
                    double s = t * c;
                    double tau = s / (1.0 + c);

                    S[p * m + p] -= t * spq;
                    S[q * m + q] += t * spq;
                    S[p * m + q] = 0.0;
                    S[q * m + p] = 0.0;

                    for (r = 0; r < m; ++r) {
                        if (r != p && r != q) {
                            double srp = S[r * m + p];
                            double srq = S[r * m + q];
                            double nrp = srp - s * (srq + tau * srp);
                            double nrq = srq + s * (srp - tau * srq);
                            S[r * m + p] = nrp;
                            S[p * m + r] = nrp;
                            S[r * m + q] = nrq;
                            S[q * m + r] = nrq;
                        }
                    }
                    for (r = 0; r < m; ++r) {
                        double vrp = V[r * m + p];
                        double vrq = V[r * m + q];
                        V[r * m + p] = vrp - s * (vrq + tau * vrp);
                        V[r * m + q] = vrq + s * (vrp - tau * vrq);
                    }
                }
            }
        }
    }

    double lam_max = 0.0;
    for (i = 0; i < m; ++i) {
        double li = S[i * m + i];
        if (li > lam_max) {
            lam_max = li;
        }
    }

    double cut = rcond * lam_max;
    memset(z, 0, (size_t)m * sizeof(double));
    if (lam_max > 0.0) {
        for (i = 0; i < m; ++i) {
            double li = S[i * m + i];
            if (li > cut && isfinite(li)) {
                double dot = 0.0;
                for (r = 0; r < m; ++r) {
                    dot += V[r * m + i] * rhs[r];
                }
                double coeff = dot / li;
                for (r = 0; r < m; ++r) {
                    z[r] += coeff * V[r * m + i];
                }
            }
        }
    }

    free(S);
    free(V);
    return 0;
}

/* Solve symmetric PSD system C @ b = X using diagonal equilibration +
 * banded Cholesky fast path, with cyclic Jacobi pseudoinverse fallback. */
static int
solve_marsh_system_c(
    const double *C,
    const double *X,
    double *b_soln,
    npy_intp M,
    npy_intp max_bw
)
{
    memset(b_soln, 0, (size_t)M * sizeof(double));

    npy_intp *act_idx = (npy_intp *)malloc((size_t)M * sizeof(npy_intp));
    if (act_idx == NULL) {
        return -1;
    }

    npy_intp r, c, k;
    npy_intp m = 0;
    for (r = 0; r < M; ++r) {
        double dr = C[r * M + r];
        if (isfinite(dr) && dr > 0.0) {
            act_idx[m++] = r;
        }
    }

    if (m == 0) {
        free(act_idx);
        return 0;
    }

    double *inv_s = (double *)malloc((size_t)m * sizeof(double));
    double *rhs = (double *)malloc((size_t)m * sizeof(double));
    double *z = (double *)malloc((size_t)m * sizeof(double));
    double *A = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    double *L = (double *)calloc((size_t)m * (size_t)m, sizeof(double));
    if (inv_s == NULL || rhs == NULL || z == NULL || A == NULL || L == NULL) {
        free(act_idx);
        free(inv_s);
        free(rhs);
        free(z);
        free(A);
        free(L);
        return -1;
    }

    for (r = 0; r < m; ++r) {
        npy_intp rr = act_idx[r];
        inv_s[r] = 1.0 / sqrt(C[rr * M + rr]);
        rhs[r] = X[rr] * inv_s[r];
    }

    npy_intp bw = max_bw < (m - 1) ? max_bw : (m - 1);
    for (r = 0; r < m; ++r) {
        npy_intp rr = act_idx[r];
        double isr = inv_s[r];
        double *arow = &A[r * m];
        const double *crow = &C[rr * M];
        for (c = 0; c < m; ++c) {
            arow[c] = crow[act_idx[c]] * isr * inv_s[c];
        }
        arow[r] = 1.0;
    }

    /* Fast path: banded Cholesky factorization L L^T = A */
    int cholesky_ok = 1;
    for (r = 0; r < m; ++r) {
        npy_intp c_start = (r > bw) ? (r - bw) : 0;
        double *lrow = &L[r * m];
        const double *arow = &A[r * m];
        for (c = c_start; c < r; ++c) {
            const double *lcrow = &L[c * m];
            double sum = arow[c];
            for (k = c_start; k < c; ++k) {
                sum -= lrow[k] * lcrow[k];
            }
            lrow[c] = sum / lcrow[c];
        }
        double diag = arow[r];
        for (k = c_start; k < r; ++k) {
            diag -= lrow[k] * lrow[k];
        }
        if (!isfinite(diag) || diag <= 1e-12) {
            cholesky_ok = 0;
            break;
        }
        lrow[r] = sqrt(diag);
    }

    if (cholesky_ok) {
        /* Forward solve L y = rhs */
        for (r = 0; r < m; ++r) {
            npy_intp k_start = (r > bw) ? (r - bw) : 0;
            const double *lrow = &L[r * m];
            double sum = rhs[r];
            for (k = k_start; k < r; ++k) {
                sum -= lrow[k] * z[k];
            }
            z[r] = sum / lrow[r];
        }
        /* Backward solve L^T z = y */
        for (r = m - 1; r >= 0; --r) {
            npy_intp k_end = (r + bw + 1 < m) ? (r + bw + 1) : m;
            double sum = z[r];
            for (k = r + 1; k < k_end; ++k) {
                sum -= L[k * m + r] * z[k];
            }
            z[r] = sum / L[r * m + r];
            if (!isfinite(z[r])) {
                cholesky_ok = 0;
                break;
            }
        }
    }

    /* Verify residual on banded solve; fall back to Jacobi pinv if ill-conditioned */
    if (cholesky_ok) {
        double rhs_norm2 = 0.0;
        double res_norm2 = 0.0;
        for (r = 0; r < m; ++r) {
            npy_intp c0 = (r > bw) ? (r - bw) : 0;
            npy_intp c1 = (r + bw + 1 < m) ? (r + bw + 1) : m;
            const double *arow = &A[r * m];
            double az = 0.0;
            for (c = c0; c < c1; ++c) {
                az += arow[c] * z[c];
            }
            double diff = az - rhs[r];
            res_norm2 += diff * diff;
            rhs_norm2 += rhs[r] * rhs[r];
        }
        if (!isfinite(res_norm2)
            || (rhs_norm2 > 0.0 && res_norm2 > 1e-14 * rhs_norm2)) {
            cholesky_ok = 0;
        }
    }

    int status = 0;
    if (!cholesky_ok) {
        status = jacobi_psd_pinv_solve(A, rhs, z, m, 1e-12);
    }

    if (status == 0) {
        for (r = 0; r < m; ++r) {
            b_soln[act_idx[r]] = z[r] * inv_s[r];
        }
    }

    free(act_idx);
    free(inv_s);
    free(rhs);
    free(z);
    free(A);
    free(L);
    return status;
}

static int
parse_apwidth(PyObject *obj, npy_intp *width_dn, npy_intp *width_up)
{
    if (obj == NULL || obj == Py_None || PyBool_Check(obj)) {
        *width_dn = 7;
        *width_up = 7;
        return 0;
    }
    if (PyFloat_Check(obj) || PyIndex_Check(obj)
        || PyArray_IsScalar(obj, Number)) {
        double v = PyFloat_AsDouble(obj);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            *width_dn = 7;
            *width_up = 7;
            return 0;
        }
        *width_dn = (npy_intp)v;
        *width_up = (npy_intp)v;
        return 0;
    }
    if (!PyUnicode_Check(obj) && !PyBytes_Check(obj)
        && PySequence_Check(obj)) {
        Py_ssize_t len = PySequence_Size(obj);
        if (len == 2) {
            PyObject *o0 = PySequence_GetItem(obj, 0);
            PyObject *o1 = PySequence_GetItem(obj, 1);
            if (o0 != NULL && o1 != NULL) {
                double v0 = PyFloat_AsDouble(o0);
                double v1 = PyFloat_AsDouble(o1);
                Py_DECREF(o0);
                Py_DECREF(o1);
                if (!PyErr_Occurred()) {
                    *width_dn = (npy_intp)v0;
                    *width_up = (npy_intp)v1;
                    return 0;
                }
                PyErr_Clear();
            } else {
                Py_XDECREF(o0);
                Py_XDECREF(o1);
                PyErr_Clear();
            }
        } else if (len < 0) {
            PyErr_Clear();
        }
    }
    *width_dn = 7;
    *width_up = 7;
    return 0;
}

/* -------------------------------------------------------------------------
 * 3. optimal_extraction_marsh89
 * ------------------------------------------------------------------------- */

static PyObject *
py_optimal_extraction_marsh89(PyObject *self, PyObject *args, PyObject *kwds)
{
    (void)self;
    static char *kwlist[] = {
        "frame",
        "residual_frame",
        "variance",
        "trace",
        "spectrum",
        "readnoise",
        "apwidth",
        "goodpixelmask",
        "npoly",
        "polyspacing",
        "pord",
        "cosmicray_sigma",
        "qmode",
        "nreject",
        "max_iter",
        NULL
    };

    PyObject *frame_obj = NULL;
    PyObject *res_obj = NULL;
    PyObject *var_obj = NULL;
    PyObject *trace_obj = NULL;
    PyObject *spec_obj = Py_None;
    double readnoise = 0.0;
    PyObject *apwidth_obj = NULL;
    PyObject *good_obj = Py_None;
    Py_ssize_t npoly = 21;
    double polyspacing = 1.0;
    Py_ssize_t pord = 2;
    double cosmicray_sigma = 5.0;
    const char *qmode = "slow-nearest";
    Py_ssize_t nreject = 100;
    Py_ssize_t max_iter = 99;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "OOOO|OdOOndndsnn", kwlist,
            &frame_obj, &res_obj, &var_obj, &trace_obj,
            &spec_obj, &readnoise, &apwidth_obj, &good_obj,
            &npoly, &polyspacing, &pord, &cosmicray_sigma,
            &qmode, &nreject, &max_iter
        )) {
        return NULL;
    }

    if (!isfinite(polyspacing) || polyspacing <= 0.0) {
        PyErr_SetString(
            PyExc_ValueError, "polyspacing must be positive and finite."
        );
        return NULL;
    }
    if (npoly < 1) {
        PyErr_SetString(PyExc_ValueError, "npoly must be at least 1.");
        return NULL;
    }
    if (pord < 0) {
        PyErr_SetString(PyExc_ValueError, "pord must be non-negative.");
        return NULL;
    }

    npy_intp width_dn = 7, width_up = 7;
    parse_apwidth(apwidth_obj, &width_dn, &width_up);

    /* Owned Python objects */
    PyArrayObject *frame_in = NULL;
    PyArrayObject *res_in = NULL;
    PyArrayObject *var_in = NULL;
    PyArrayObject *trace_in = NULL;
    PyArrayObject *spec_in = NULL;
    PyArrayObject *good_in = NULL;

    PyArrayObject *spec_out_arr = NULL;
    PyArrayObject *err_out_arr = NULL;
    PyArrayObject *opt_out_arr = NULL;
    PyArrayObject *prof_out_arr = NULL;
    PyArrayObject *var0_out_arr = NULL;
    PyObject *result = NULL;

    /* Owned heap buffers */
    double *frame_T = NULL;
    double *res_T = NULL;
    double *var_T = NULL;
    double *sky_sub = NULL;
    unsigned char *good_T = NULL;
    unsigned char *q_mask = NULL;
    double *spec_arr = NULL;
    double *jjnorm = NULL;
    double *jjnorm_pow = NULL;
    npy_intp *q_lo = NULL;
    npy_intp *q_hi = NULL;
    double *q_vals = NULL;
    npy_intp *col_q_lo = NULL;
    npy_intp *col_q_hi = NULL;
    double *H_buf = NULL;
    double *X_vec = NULL;
    double *C_mat = NULL;
    double *b_soln = NULL;
    double *col_inv_e = NULL;
    double *col_w_e = NULL;
    double *g_col = NULL;
    npy_intp *col_best_i = NULL;
    double *col_best_chi2 = NULL;
    OutlierEntry *outliers = NULL;

    /* Convert input arrays */
    frame_in = (PyArrayObject *)PyArray_FROM_OTF(
        frame_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED
    );
    if (frame_in == NULL) {
        goto cleanup;
    }
    if (PyArray_NDIM(frame_in) != 2) {
        PyErr_SetString(PyExc_ValueError, "frame must be a 2D array.");
        goto cleanup;
    }

    npy_intp n_spat = PyArray_DIM(frame_in, 0); /* spatial_size */
    npy_intp n_spec = PyArray_DIM(frame_in, 1); /* spectral_size */

    res_in = (PyArrayObject *)PyArray_FROM_OTF(
        res_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED
    );
    if (res_in == NULL) {
        goto cleanup;
    }
    if (PyArray_NDIM(res_in) != 2
        || PyArray_DIM(res_in, 0) != n_spat
        || PyArray_DIM(res_in, 1) != n_spec) {
        PyErr_SetString(
            PyExc_ValueError, "residual_frame shape must match frame shape."
        );
        goto cleanup;
    }

    var_in = (PyArrayObject *)PyArray_FROM_OTF(
        var_obj, NPY_DOUBLE, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED
    );
    if (var_in == NULL) {
        goto cleanup;
    }
    if (PyArray_NDIM(var_in) != 2
        || PyArray_DIM(var_in, 0) != n_spat
        || PyArray_DIM(var_in, 1) != n_spec) {
        PyErr_SetString(
            PyExc_ValueError, "variance shape must match frame shape."
        );
        goto cleanup;
    }

    const double *trace_ptr = NULL;
    npy_intp n_trace = 0;
    trace_in = as_1d_double_array(trace_obj, &trace_ptr, &n_trace);
    if (trace_in == NULL) {
        goto cleanup;
    }
    if (n_trace != n_spec) {
        PyErr_Format(
            PyExc_ValueError,
            "trace length (%zd) must match spectral size (%zd).",
            (Py_ssize_t)n_trace, (Py_ssize_t)n_spec
        );
        goto cleanup;
    }

    const double *spec_in_ptr = NULL;
    npy_intp n_spec_in = 0;
    if (spec_obj != Py_None) {
        spec_in = as_1d_double_array(spec_obj, &spec_in_ptr, &n_spec_in);
        if (spec_in == NULL) {
            goto cleanup;
        }
        if (n_spec_in != n_spec) {
            PyErr_Format(
                PyExc_ValueError,
                "spectrum length (%zd) must match spectral size (%zd).",
                (Py_ssize_t)n_spec_in, (Py_ssize_t)n_spec
            );
            goto cleanup;
        }
    }

    const npy_bool *good_in_ptr = NULL;
    if (good_obj != Py_None) {
        good_in = (PyArrayObject *)PyArray_FROM_OTF(
            good_obj, NPY_BOOL, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED
        );
        if (good_in == NULL) {
            goto cleanup;
        }
        if (PyArray_NDIM(good_in) != 2
            || PyArray_DIM(good_in, 0) != n_spat
            || PyArray_DIM(good_in, 1) != n_spec) {
            PyErr_SetString(
                PyExc_ValueError,
                "goodpixelmask shape must match frame shape."
            );
            goto cleanup;
        }
        good_in_ptr = (const npy_bool *)PyArray_DATA(good_in);
    }

    /* Allocate output arrays */
    {
        npy_intp d1[1] = { n_spec };
        npy_intp d2[2] = { n_spec, n_spat };
        spec_out_arr = (PyArrayObject *)PyArray_ZEROS(1, d1, NPY_DOUBLE, 0);
        err_out_arr = (PyArrayObject *)PyArray_EMPTY(1, d1, NPY_DOUBLE, 0);
        opt_out_arr = (PyArrayObject *)PyArray_ZEROS(1, d1, NPY_BOOL, 0);
        prof_out_arr = (PyArrayObject *)PyArray_ZEROS(2, d2, NPY_DOUBLE, 0);
        var0_out_arr = (PyArrayObject *)PyArray_EMPTY(2, d2, NPY_DOUBLE, 0);
        if (spec_out_arr == NULL || err_out_arr == NULL || opt_out_arr == NULL
            || prof_out_arr == NULL || var0_out_arr == NULL) {
            goto cleanup;
        }
    }

    double *spec_out = (double *)PyArray_DATA(spec_out_arr);
    double *err_out = (double *)PyArray_DATA(err_out_arr);
    npy_bool *opt_out = (npy_bool *)PyArray_DATA(opt_out_arr);
    double *prof_out = (double *)PyArray_DATA(prof_out_arr);
    double *var0_out = (double *)PyArray_DATA(var0_out_arr);

    npy_intp j, i, k, d, n, m_idx;
    for (j = 0; j < n_spec; ++j) {
        err_out[j] = 9e9;
    }

    if (n_spat == 0 || n_spec == 0) {
        result = Py_BuildValue(
            "(OOOOO)",
            spec_out_arr, err_out_arr, opt_out_arr, prof_out_arr, var0_out_arr
        );
        goto cleanup;
    }

    /* Transpose inputs to contiguous (n_spec, n_spat) layout without mutating inputs */
    size_t n_pix = (size_t)n_spec * (size_t)n_spat;
    frame_T = (double *)malloc(n_pix * sizeof(double));
    res_T = (double *)malloc(n_pix * sizeof(double));
    var_T = (double *)malloc(n_pix * sizeof(double));
    sky_sub = (double *)malloc(n_pix * sizeof(double));
    good_T = (unsigned char *)malloc(n_pix * sizeof(unsigned char));
    q_mask = (unsigned char *)calloc(n_pix, sizeof(unsigned char));
    spec_arr = (double *)malloc((size_t)n_spec * sizeof(double));
    if (frame_T == NULL || res_T == NULL || var_T == NULL || sky_sub == NULL
        || good_T == NULL || q_mask == NULL || spec_arr == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }

    const double *f_raw = (const double *)PyArray_DATA(frame_in);
    const double *r_raw = (const double *)PyArray_DATA(res_in);
    const double *v_raw = (const double *)PyArray_DATA(var_in);
    double rn2 = readnoise * readnoise;
    npy_intp n_good_total = 0;

    for (i = 0; i < n_spat; ++i) {
        const double *f_row = &f_raw[i * n_spec];
        const double *r_row = &r_raw[i * n_spec];
        const double *v_row = &v_raw[i * n_spec];
        const npy_bool *g_row = (good_in_ptr != NULL) ? &good_in_ptr[i * n_spec] : NULL;
        for (j = 0; j < n_spec; ++j) {
            npy_intp dst = j * n_spat + i;
            double fv = f_row[j];
            double rv = r_row[j];
            double vv = v_row[j];
            if (!isfinite(rv)) {
                rv = 0.0;
            }
            frame_T[dst] = fv;
            res_T[dst] = rv;
            var_T[dst] = vv;
            var0_out[dst] = fabs(rv) + rn2;
            sky_sub[dst] = isfinite(fv) ? (fv - rv) : 0.0;

            int g_ok = (g_row == NULL || g_row[j] != 0)
                && isfinite(fv) && isfinite(vv) && (vv > 0.0);
            good_T[dst] = (unsigned char)g_ok;
            if (g_ok) {
                n_good_total++;
            }
        }
    }

    /* Initial spectrum estimate */
    if (spec_in_ptr == NULL) {
        npy_intp n_near = n_good_total < 8 ? n_good_total : 8;
        for (j = 0; j < n_spec; ++j) {
            double tj = trace_ptr[j];
            if (!isfinite(tj)) {
                spec_arr[j] = 0.0;
                continue;
            }
            npy_intp lo = (npy_intp)tj - width_dn;
            npy_intp hi = (npy_intp)tj + width_up + 1;
            if (lo < 0) lo = 0;
            if (hi > n_spat) hi = n_spat;
            double ssum = 0.0;
            for (i = lo; i < hi; ++i) {
                npy_intp idx = j * n_spat + i;
                if (good_T[idx]) {
                    ssum += sky_sub[idx];
                } else if (n_near > 0) {
                    ssum += interp_nearest_good_pixel(
                        sky_sub, good_T, n_spec, n_spat, j, i, n_near
                    );
                }
            }
            spec_arr[j] = ssum;
        }
    } else {
        for (j = 0; j < n_spec; ++j) {
            double sv = spec_in_ptr[j];
            spec_arr[j] = isfinite(sv) ? sv : 0.0;
        }
    }

    /* Build compact sparse Q representation */
    npy_intp K = (npy_intp)npoly;
    npy_intp N = (npy_intp)(pord + 1);
    npy_intp M = K * N;
    npy_intp n_pow = 2 * N - 1;
    int is_linear = (strcmp(qmode, "fast-linear") == 0
                     || strcmp(qmode, "slow-linear") == 0);
    double invs = 1.0 / polyspacing;
    double half_kp = 0.5 * (double)(K - 1);
    double cap_near = polyspacing < 1.0 ? polyspacing : 1.0;

    npy_intp max_span = is_linear
        ? ((npy_intp)ceil(2.0 * polyspacing + 1.0) + 2)
        : ((npy_intp)ceil(polyspacing + 1.0) + 2);
    if (max_span > n_spat) {
        max_span = n_spat;
    }
    if (max_span < 1) {
        max_span = 1;
    }

    size_t jk_total = (size_t)n_spec * (size_t)K;
    q_lo = (npy_intp *)calloc(jk_total, sizeof(npy_intp));
    q_hi = (npy_intp *)calloc(jk_total, sizeof(npy_intp));
    q_vals = (double *)calloc(jk_total * (size_t)max_span, sizeof(double));
    col_q_lo = (npy_intp *)malloc((size_t)n_spec * sizeof(npy_intp));
    col_q_hi = (npy_intp *)malloc((size_t)n_spec * sizeof(npy_intp));
    if (q_lo == NULL || q_hi == NULL || q_vals == NULL
        || col_q_lo == NULL || col_q_hi == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }

    int any_q_nonzero = 0;
    for (j = 0; j < n_spec; ++j) {
        double tj = trace_ptr[j];
        npy_intp c_lo = n_spat;
        npy_intp c_hi = 0;
        if (!isfinite(tj)) {
            col_q_lo[j] = 0;
            col_q_hi[j] = 0;
            continue;
        }
        unsigned char *qm_row = &q_mask[j * n_spat];
        for (k = 0; k < K; ++k) {
            double xkj = tj + polyspacing * ((double)k - half_kp);
            npy_intp i_start, i_end;
            if (is_linear) {
                i_start = (npy_intp)floor(xkj - polyspacing - 0.5);
                i_end = (npy_intp)ceil(xkj + polyspacing + 0.5);
            } else {
                double hr = 0.5 * (polyspacing + 1.0);
                i_start = (npy_intp)floor(xkj - hr);
                i_end = (npy_intp)ceil(xkj + hr);
            }
            if (i_start < 0) i_start = 0;
            if (i_end >= n_spat) i_end = n_spat - 1;
            if (i_start > i_end) {
                continue;
            }

            npy_intp first_pos = -1;
            npy_intp last_pos = -1;
            double *qslot = &q_vals[(j * K + k) * max_span];
            double xms = xkj - polyspacing;
            double xps = xkj + polyspacing;
            double xkjs = xkj * invs;

            for (i = i_start; i <= i_end; ++i) {
                double qval;
                if (is_linear) {
                    double ip05 = (double)i + 0.5;
                    double im05 = (double)i - 0.5;
                    if (ip05 <= xms || im05 >= xps) {
                        qval = 0.0;
                    } else if (im05 > xkj) {
                        double lim1 = im05;
                        double lim2 = ip05 < xps ? ip05 : xps;
                        qval = (lim2 - lim1)
                            * (1.0 + xkjs - 0.5 * invs * (lim1 + lim2));
                    } else if (ip05 < xkj) {
                        double lim1 = im05 > xms ? im05 : xms;
                        double lim2 = ip05;
                        qval = (lim2 - lim1)
                            * (1.0 - xkjs + 0.5 * invs * (lim1 + lim2));
                    } else {
                        double lim1 = im05 > xms ? im05 : xms;
                        double lim2 = ip05 < xps ? ip05 : xps;
                        qval = (lim2 - lim1)
                            + invs * (
                                xkj * (-xkj + lim1 + lim2)
                                - 0.5 * (lim1 * lim1 + lim2 * lim2)
                            );
                    }
                    if (qval < 0.0) {
                        qval = 0.0;
                    }
                } else {
                    double v = 0.5 * (polyspacing + 1.0) - fabs(xkj - (double)i);
                    if (v > cap_near) {
                        v = cap_near;
                    }
                    qval = v > 0.0 ? v : 0.0;
                }

                if (qval > 0.0) {
                    if (first_pos < 0) {
                        first_pos = i;
                    }
                    last_pos = i;
                    if (i - first_pos < max_span) {
                        qslot[i - first_pos] = qval;
                    }
                    qm_row[i] = 1;
                    any_q_nonzero = 1;
                } else if (first_pos >= 0 && (i - first_pos) < max_span) {
                    qslot[i - first_pos] = 0.0;
                }
            }

            if (first_pos >= 0) {
                npy_intp end_excl = last_pos + 1;
                if (end_excl - first_pos > max_span) {
                    end_excl = first_pos + max_span;
                }
                q_lo[j * K + k] = first_pos;
                q_hi[j * K + k] = end_excl;
                if (first_pos < c_lo) c_lo = first_pos;
                if (end_excl > c_hi) c_hi = end_excl;
            }
        }
        if (c_lo < c_hi) {
            col_q_lo[j] = c_lo;
            col_q_hi[j] = c_hi;
        } else {
            col_q_lo[j] = 0;
            col_q_hi[j] = 0;
        }
    }

    if (!any_q_nonzero) {
        result = Py_BuildValue(
            "(OOOOO)",
            spec_out_arr, err_out_arr, opt_out_arr, prof_out_arr, var0_out_arr
        );
        goto cleanup;
    }

    /* Precompute normalized spectral coordinate powers */
    jjnorm = (double *)malloc((size_t)n_spec * sizeof(double));
    jjnorm_pow = (double *)malloc((size_t)n_spec * (size_t)n_pow * sizeof(double));
    if (jjnorm == NULL || jjnorm_pow == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }
    for (j = 0; j < n_spec; ++j) {
        double xj = (n_spec > 1) ? (-1.0 + 2.0 * (double)j / (double)(n_spec - 1)) : -1.0;
        jjnorm[j] = xj;
        double *xp = &jjnorm_pow[j * n_pow];
        double pval = 1.0;
        for (n = 0; n < n_pow; ++n) {
            xp[n] = pval;
            pval *= xj;
        }
    }

    /* Exact conservative polynomial overlap bound */
    double dk_bound = (is_linear ? 2.0 : 1.0) + invs;
    npy_intp max_dk = (npy_intp)floor(dk_bound) + 1;
    if (max_dk >= K) {
        max_dk = K - 1;
    }
    npy_intp n_dk = max_dk + 1;
    npy_intp max_bw = n_dk * N - 1;

    H_buf = (double *)malloc((size_t)K * (size_t)n_dk * (size_t)n_pow * sizeof(double));
    X_vec = (double *)malloc((size_t)M * sizeof(double));
    C_mat = (double *)malloc((size_t)M * (size_t)M * sizeof(double));
    b_soln = (double *)malloc((size_t)M * sizeof(double));
    col_inv_e = (double *)malloc((size_t)n_spat * sizeof(double));
    col_w_e = (double *)malloc((size_t)n_spat * sizeof(double));
    g_col = (double *)malloc((size_t)K * sizeof(double));
    col_best_i = (npy_intp *)malloc((size_t)n_spec * sizeof(npy_intp));
    col_best_chi2 = (double *)malloc((size_t)n_spec * sizeof(double));
    outliers = (OutlierEntry *)malloc((size_t)n_spec * sizeof(OutlierEntry));

    if (H_buf == NULL || X_vec == NULL || C_mat == NULL || b_soln == NULL
        || col_inv_e == NULL || col_w_e == NULL || g_col == NULL
        || col_best_i == NULL || col_best_chi2 == NULL || outliers == NULL) {
        PyErr_NoMemory();
        goto cleanup;
    }

    Py_ssize_t max_iter_clamped = max_iter >= 1 ? max_iter : 1;
    double cr_thresh = cosmicray_sigma * cosmicray_sigma;
    int new_bad_pixels = 1;
    Py_ssize_t iteration = 0;

    while (new_bad_pixels && iteration < max_iter_clamped) {
        iteration++;

        /* 1. Assemble X and Hankel-collapsed H in one sequential pass over j */
        memset(X_vec, 0, (size_t)M * sizeof(double));
        memset(H_buf, 0, (size_t)K * (size_t)n_dk * (size_t)n_pow * sizeof(double));

        for (j = 0; j < n_spec; ++j) {
            double sj = spec_arr[j];
            npy_intp qlo_j = col_q_lo[j];
            npy_intp qhi_j = col_q_hi[j];
            if (sj == 0.0 || qlo_j >= qhi_j) {
                continue;
            }
            double sj2 = sj * sj;
            const unsigned char *g_row = &good_T[j * n_spat];
            const double *v_row = &var_T[j * n_spat];
            const double *s_row = &sky_sub[j * n_spat];

            for (i = qlo_j; i < qhi_j; ++i) {
                double vv = v_row[i];
                if (g_row[i] && isfinite(vv) && vv > 0.0) {
                    double iv = 1.0 / vv;
                    col_inv_e[i] = sj2 * iv;
                    col_w_e[i] = s_row[i] * sj * iv;
                } else {
                    col_inv_e[i] = 0.0;
                    col_w_e[i] = 0.0;
                }
            }

            const double *xp = &jjnorm_pow[j * n_pow];
            const npy_intp *lo_row = &q_lo[j * K];
            const npy_intp *hi_row = &q_hi[j * K];

            for (k = 0; k < K; ++k) {
                npy_intp lo_k = lo_row[k];
                npy_intp hi_k = hi_row[k];
                if (lo_k >= hi_k) {
                    continue;
                }
                const double *qk = &q_vals[(j * K + k) * max_span];

                double u_k = 0.0;
                for (i = lo_k; i < hi_k; ++i) {
                    u_k += qk[i - lo_k] * col_w_e[i];
                }
                if (u_k != 0.0) {
                    double *xk = &X_vec[k * N];
                    for (n = 0; n < N; ++n) {
                        xk[n] += u_k * xp[n];
                    }
                }

                npy_intp d_limit = (K - k) < n_dk ? (K - k) : n_dk;
                for (d = 0; d < d_limit; ++d) {
                    npy_intp l = k + d;
                    npy_intp lo_l = lo_row[l];
                    npy_intp hi_l = hi_row[l];
                    npy_intp o_lo = lo_k > lo_l ? lo_k : lo_l;
                    npy_intp o_hi = hi_k < hi_l ? hi_k : hi_l;
                    if (o_lo >= o_hi) {
                        continue;
                    }
                    const double *ql = &q_vals[(j * K + l) * max_span];
                    double m_kl = 0.0;
                    for (i = o_lo; i < o_hi; ++i) {
                        m_kl += qk[i - lo_k] * ql[i - lo_l] * col_inv_e[i];
                    }
                    if (m_kl != 0.0) {
                        double *hptr = &H_buf[(k * n_dk + d) * n_pow];
                        for (n = 0; n < n_pow; ++n) {
                            hptr[n] += m_kl * xp[n];
                        }
                    }
                }
            }
        }

        /* 2. Scatter H into symmetric C matrix */
        memset(C_mat, 0, (size_t)M * (size_t)M * sizeof(double));
        for (k = 0; k < K; ++k) {
            npy_intp d_limit = (K - k) < n_dk ? (K - k) : n_dk;
            for (d = 0; d < d_limit; ++d) {
                npy_intp l = k + d;
                const double *hptr = &H_buf[(k * n_dk + d) * n_pow];
                for (n = 0; n < N; ++n) {
                    npy_intp r_idx = k * N + n;
                    for (m_idx = 0; m_idx < N; ++m_idx) {
                        npy_intp c_idx = l * N + m_idx;
                        double val = hptr[n + m_idx];
                        C_mat[r_idx * M + c_idx] = val;
                        if (d > 0) {
                            C_mat[c_idx * M + r_idx] = val;
                        }
                    }
                }
            }
        }

        /* 3. Solve symmetric normal equations C @ b = X */
        if (solve_marsh_system_c(C_mat, X_vec, b_soln, M, max_bw) != 0) {
            PyErr_NoMemory();
            goto cleanup;
        }

        /* 4. Evaluate profile, normalize, revise variance0, detect per-column
         *    worst outlier */
        npy_intp n_outliers = 0;
        for (j = 0; j < n_spec; ++j) {
            double xj = jjnorm[j];
            for (k = 0; k < K; ++k) {
                const double *ak = &b_soln[k * N];
                double val = ak[N - 1];
                for (n = N - 2; n >= 0; --n) {
                    val = val * xj + ak[n];
                }
                g_col[k] = val;
            }

            double *p_row = &prof_out[j * n_spat];
            memset(p_row, 0, (size_t)n_spat * sizeof(double));

            const npy_intp *lo_row = &q_lo[j * K];
            const npy_intp *hi_row = &q_hi[j * K];
            for (k = 0; k < K; ++k) {
                npy_intp lo_k = lo_row[k];
                npy_intp hi_k = hi_row[k];
                if (lo_k >= hi_k) {
                    continue;
                }
                const double *qk = &q_vals[(j * K + k) * max_span];
                double gk = g_col[k];
                for (i = lo_k; i < hi_k; ++i) {
                    p_row[i] += qk[i - lo_k] * gk;
                }
            }

            npy_intp qlo_j = col_q_lo[j];
            npy_intp qhi_j = col_q_hi[j];
            double col_sum = 0.0;
            for (i = qlo_j; i < qhi_j; ++i) {
                double pv = p_row[i];
                if (!isfinite(pv) || pv < 0.0) {
                    p_row[i] = 0.0;
                } else {
                    col_sum += pv;
                }
            }
            if (col_sum > 0.0 && isfinite(col_sum)) {
                double inv_cs = 1.0 / col_sum;
                for (i = qlo_j; i < qhi_j; ++i) {
                    p_row[i] *= inv_cs;
                }
            } else {
                for (i = qlo_j; i < qhi_j; ++i) {
                    p_row[i] = 0.0;
                }
            }

            double sj = spec_arr[j];
            const double *f_row = &frame_T[j * n_spat];
            const double *r_row = &res_T[j * n_spat];
            double *v0_row = &var0_out[j * n_spat];
            double *v_row = &var_T[j * n_spat];
            const unsigned char *g_row = &good_T[j * n_spat];
            const unsigned char *qm_row = &q_mask[j * n_spat];

            npy_intp best_i = -1;
            double best_chi2 = cr_thresh;

            for (i = 0; i < n_spat; ++i) {
                double model_data = sj * p_row[i] + r_row[i];
                double v0 = fabs(model_data) + rn2;
                v0_row[i] = v0;
                v_row[i] = v0;

                if (g_row[i] && qm_row[i] && v0 > 0.0
                    && isfinite(f_row[i]) && isfinite(model_data)) {
                    double diff = f_row[i] - model_data;
                    double chi2 = (diff * diff) / v0;
                    if (chi2 > best_chi2) {
                        best_chi2 = chi2;
                        best_i = i;
                    }
                }
            }

            col_best_i[j] = best_i;
            col_best_chi2[j] = best_chi2;
            if (best_i >= 0) {
                outliers[n_outliers].chi2 = best_chi2;
                outliers[n_outliers].col = j;
                n_outliers++;
            }
        }

        /* 5. Reject up to nreject worst column outliers (max 1 pixel/column) */
        if (nreject > 0 && n_outliers > 0) {
            npy_intp to_reject = n_outliers;
            if (n_outliers > (npy_intp)nreject) {
                qsort(
                    outliers, (size_t)n_outliers, sizeof(OutlierEntry),
                    cmp_outlier_desc
                );
                to_reject = (npy_intp)nreject;
            }
            for (k = 0; k < to_reject; ++k) {
                npy_intp cj = outliers[k].col;
                good_T[cj * n_spat + col_best_i[cj]] = 0;
            }
            new_bad_pixels = 1;
        } else {
            new_bad_pixels = 0;
        }

        /* 6. Optimal Spectral Extraction (Horne Step 8) with goodpixelmask */
        for (j = 0; j < n_spec; ++j) {
            double tj = trace_ptr[j];
            if (!isfinite(tj)) {
                spec_out[j] = 0.0;
                err_out[j] = 9e9;
                opt_out[j] = 0;
                continue;
            }
            npy_intp lo = (npy_intp)tj - width_dn;
            npy_intp hi = (npy_intp)tj + width_up + 1;
            if (lo < 0) lo = 0;
            if (hi > n_spat) hi = n_spat;
            if (lo >= hi) {
                spec_out[j] = 0.0;
                err_out[j] = 9e9;
                opt_out[j] = 0;
                continue;
            }

            const double *p_row = &prof_out[j * n_spat];
            const double *v0_row = &var0_out[j * n_spat];
            const double *s_row = &sky_sub[j * n_spat];
            const unsigned char *g_row = &good_T[j * n_spat];

            double denom = 0.0;
            double num = 0.0;
            double p_sum = 0.0;
            for (i = lo; i < hi; ++i) {
                if (!g_row[i]) {
                    continue;
                }
                double pv = p_row[i];
                double vv = v0_row[i];
                double dv = s_row[i];
                if (isfinite(pv) && isfinite(vv) && vv > 0.0 && isfinite(dv)) {
                    double inv_v = 1.0 / vv;
                    double p_inv_v = pv * inv_v;
                    denom += p_inv_v * pv;
                    num += p_inv_v * dv;
                    p_sum += pv;
                }
            }

            if (!isfinite(denom) || denom <= 0.0) {
                spec_out[j] = 0.0;
                err_out[j] = 9e9;
                opt_out[j] = 0;
            } else {
                double flux_j = num / denom;
                double var_j = p_sum / denom;
                spec_out[j] = flux_j;
                err_out[j] = sqrt(var_j > 0.0 ? var_j : 0.0);
                opt_out[j] = 1;
                if (new_bad_pixels) {
                    spec_arr[j] = flux_j;
                }
            }
        }
    }

    result = Py_BuildValue(
        "(OOOOO)",
        spec_out_arr, err_out_arr, opt_out_arr, prof_out_arr, var0_out_arr
    );

cleanup:
    free(frame_T);
    free(res_T);
    free(var_T);
    free(sky_sub);
    free(good_T);
    free(q_mask);
    free(spec_arr);
    free(jjnorm);
    free(jjnorm_pow);
    free(q_lo);
    free(q_hi);
    free(q_vals);
    free(col_q_lo);
    free(col_q_hi);
    free(H_buf);
    free(X_vec);
    free(C_mat);
    free(b_soln);
    free(col_inv_e);
    free(col_w_e);
    free(g_col);
    free(col_best_i);
    free(col_best_chi2);
    free(outliers);

    Py_XDECREF(frame_in);
    Py_XDECREF(res_in);
    Py_XDECREF(var_in);
    Py_XDECREF(trace_in);
    Py_XDECREF(spec_in);
    Py_XDECREF(good_in);
    Py_XDECREF(spec_out_arr);
    Py_XDECREF(err_out_arr);
    Py_XDECREF(opt_out_arr);
    Py_XDECREF(prof_out_arr);
    Py_XDECREF(var0_out_arr);
    return result;
}

/* -------------------------------------------------------------------------
 * Module registration
 * ------------------------------------------------------------------------- */

static PyMethodDef extraction_methods[] = {
    {
        "tophat_extraction",
        (PyCFunction)(void (*)(void))py_tophat_extraction,
        METH_VARARGS | METH_KEYWORDS,
        "C-accelerated tophat aperture extraction."
    },
    {
        "optimal_extraction_horne86",
        (PyCFunction)(void (*)(void))py_optimal_extraction_horne86,
        METH_VARARGS | METH_KEYWORDS,
        "C-accelerated Horne (1986) optimal spectral extraction."
    },
    {
        "optimal_extraction_marsh89",
        (PyCFunction)(void (*)(void))py_optimal_extraction_marsh89,
        METH_VARARGS | METH_KEYWORDS,
        "C-accelerated Marsh (1989) optimal spectral extraction."
    },
    { NULL, NULL, 0, NULL }
};

static struct PyModuleDef extraction_module = {
    PyModuleDef_HEAD_INIT,
    "_extraction",
    "C extension accelerating spectral extraction routines.",
    -1,
    extraction_methods,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC
PyInit__extraction(void)
{
    import_array();
    return PyModule_Create(&extraction_module);
}
