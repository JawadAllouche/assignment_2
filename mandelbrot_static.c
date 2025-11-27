#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define WIDTH 640
#define HEIGHT 480
#define MAX_ITER 255

struct complex {
    double real;
    double imag;
};

int cal_pixel(struct complex c) {
    double z_real = 0;
    double z_imag = 0;
    double z_real2, z_imag2, lengthsq;
    int iter = 0;
    do {
        z_real2 = z_real * z_real;
        z_imag2 = z_imag * z_imag;
        z_imag = 2 * z_real * z_imag + c.imag;
        z_real = z_real2 - z_imag2 + c.real;
        lengthsq = z_real2 + z_imag2;
        iter++;
    } while ((iter < MAX_ITER) && (lengthsq < 4.0));
    return iter;
}

void save_pgm(const char *filename, int image[HEIGHT][WIDTH]) {
    FILE *pgmimg;
    int temp;
    pgmimg = fopen(filename, "wb");
    fprintf(pgmimg, "P2\n");
    fprintf(pgmimg, "%d %d\n", WIDTH, HEIGHT);
    fprintf(pgmimg, "255\n");
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            temp = image[i][j];
            fprintf(pgmimg, "%d ", temp);
        }
        fprintf(pgmimg, "\n");
    }
    fclose(pgmimg);
}

int main(int argc, char *argv[]) {
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int N = 10;           
    double AVG = 0.0;  
    int base_rows = HEIGHT / size;
    int remainder = HEIGHT % size;
    int local_rows = base_rows + (rank < remainder ? 1 : 0);
    int start_row;
    if (rank < remainder) {
        start_row = rank * (base_rows + 1);
    } else {
        start_row = remainder * (base_rows + 1)
                  + (rank - remainder) * base_rows;
    }
    int *local_image = (int *)malloc(local_rows * WIDTH * sizeof(int));
    int *global_image = NULL;
    int *recvcounts = NULL;
    int *displs = NULL;
    if (rank == 0) {
        global_image = (int *)malloc(HEIGHT * WIDTH * sizeof(int));
        recvcounts   = (int *)malloc(size * sizeof(int));
        displs       = (int *)malloc(size * sizeof(int));
        for (int r = 0; r < size; r++) {
            int lr = base_rows + (r < remainder ? 1 : 0);
            recvcounts[r] = lr * WIDTH;
            int sr;
            if (r < remainder) {
                sr = r * (base_rows + 1);
            } else {
                sr = remainder * (base_rows + 1)
                   + (r - remainder) * base_rows;
            }
            displs[r] = sr * WIDTH;
        }
    }

    for (int k = 0; k < N; k++) {
        MPI_Barrier(MPI_COMM_WORLD); 
        double t0 = MPI_Wtime();  
        for (int i = 0; i < local_rows; i++) {
            int global_i = start_row + i; 
            for (int j = 0; j < WIDTH; j++) {
                struct complex c;
                c.real = (j - WIDTH / 2.0) * 4.0 / WIDTH;
                c.imag = (global_i - HEIGHT / 2.0) * 4.0 / HEIGHT;
                local_image[i * WIDTH + j] = cal_pixel(c);
            }
        }

        double t1 = MPI_Wtime();  
        double total_time = t1 - t0;
        MPI_Gatherv(local_image, local_rows * WIDTH, MPI_INT,
                    global_image, recvcounts, displs, MPI_INT,
                    0, MPI_COMM_WORLD);
        if (rank == 0) {
            AVG += total_time;
            printf("Static: execution time of trial [%d]: %f seconds\n",
                   k + 1, total_time);
        }
    }
    if (rank == 0) {
        int (*image2d)[WIDTH] = (int (*)[WIDTH])global_image;
        save_pgm("mandelbrot_static.pgm", image2d);
        printf("Static: average execution time over %d trials: %f ms\n",
               N, (AVG / N) * 1000.0);
    }
    free(local_image);
    if (rank == 0) {
        free(global_image);
        free(recvcounts);
        free(displs);
    }
    MPI_Finalize();
    return 0;
}
