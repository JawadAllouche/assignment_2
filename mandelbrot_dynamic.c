#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define WIDTH 640
#define HEIGHT 480
#define MAX_ITER 255
#define WORKTAG 1
#define DIETAG  2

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

void master(int size, int N) {
    int image[HEIGHT][WIDTH];
    double AVG = 0.0;
    int num_workers = size - 1;
    for (int trial = 0; trial < N; trial++) {
        int next_row = 0;       
        int rows_received = 0; 
        MPI_Barrier(MPI_COMM_WORLD); 
        double t0 = MPI_Wtime();  
        for (int worker = 1; worker <= num_workers && next_row < HEIGHT; worker++) {
            MPI_Send(&next_row, 1, MPI_INT, worker, WORKTAG, MPI_COMM_WORLD);
            next_row++;
        }
        int row_buffer[WIDTH];
        MPI_Status status;
        while (rows_received < HEIGHT) {
            MPI_Recv(row_buffer, WIDTH, MPI_INT,
                     MPI_ANY_SOURCE, MPI_ANY_TAG,
                     MPI_COMM_WORLD, &status);
            int row_index = status.MPI_TAG;  
            int worker_rank = status.MPI_SOURCE;
            for (int j = 0; j < WIDTH; j++) {
                image[row_index][j] = row_buffer[j];
            }
            rows_received++;
            if (next_row < HEIGHT) {
                MPI_Send(&next_row, 1, MPI_INT, worker_rank, WORKTAG, MPI_COMM_WORLD);
                next_row++;
            } else {
                int dummy = -1;
                MPI_Send(&dummy, 1, MPI_INT, worker_rank, DIETAG, MPI_COMM_WORLD);
            }
        }
        double t1 = MPI_Wtime();
        double elapsed = t1 - t0;
        AVG += elapsed;
        printf("Dynamic: execution time of trial [%d]: %f seconds\n",
               trial + 1, elapsed);
    }
    save_pgm("mandelbrot_dynamic.pgm", image);
    printf("Dynamic: average execution time over %d trials: %f ms\n",
           N, (AVG / N) * 1000.0);
}

void worker(int rank) {
    int row;
    int row_buffer[WIDTH];
    MPI_Status status;
    while (1) {
        MPI_Recv(&row, 1, MPI_INT, 0,
                 MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        if (status.MPI_TAG == DIETAG) {
            break;
        }
        for (int j = 0; j < WIDTH; j++) {
            struct complex c;
            c.real = (j - WIDTH / 2.0) * 4.0 / WIDTH;
            c.imag = (row - HEIGHT / 2.0) * 4.0 / HEIGHT;
            row_buffer[j] = cal_pixel(c);
        }
        MPI_Send(row_buffer, WIDTH, MPI_INT, 0, row, MPI_COMM_WORLD);
    }
}

int main(int argc, char *argv[]) {
    int rank, size;
    int N = 10;  
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (rank == 0) {
        master(size, N);
    } else {
        worker(rank);
    }
    MPI_Finalize();
    return 0;
}
