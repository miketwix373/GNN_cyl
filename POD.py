import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import matplotlib.pyplot as plt
import glob
import os
from scipy.interpolate import griddata

class POD:
    def __init__(self, case_path, data_type='dns'):
        self.case_path = case_path
        self.data_type = data_type
        # Initialize all attributes
        self.field_data = self.mesh_points = self.pod_modes = None
        self.energy_content = self.mean_field = self.fluctuation_rms = None
        self.pressure_data = self.pressure_theta = self.pressure_mean = self.pressure_rms = None
        self.normal_data = self.normal_mean = self.normal_rms = None
        self.tangential_data = self.tangential_mean = self.tangential_rms = None
        self.nx = self.ny = None
        
    def load_data(self):
        """Load velocity field data"""
        try:
            if self.data_type == 'dns':
                self._load_dns_data()
            else:
                self._load_openfoam_data()
            print(f"Loaded {self.field_data.shape[1]} snapshots, {self.field_data.shape[0]} points")
        except Exception as e:
            print(f"Error loading data: {e}")
            raise

    def _load_dns_data(self):
        """Load DNS data from .npz files"""
        files = [f for f in sorted(glob.glob(f"{self.case_path}/*.npz")) 
                if not any(skip in os.path.basename(f).lower() 
                         for skip in ['metrics', 'pwall', 'force_history'])]
        
        if not files:
            raise FileNotFoundError(f"No DNS data files found in {self.case_path}")
        
        data_list = []
        for i, f in enumerate(files):
            print(f"Loading DNS {i+1}/{len(files)}: {os.path.basename(f)}")
            data = np.load(f)
            
            if i == 0:  # Setup grid from first file
                x, y = data['x'], data['y']
                if x.ndim == 1 and y.ndim == 1:
                    X, Y = np.meshgrid(x, y, indexing='ij')
                    self.mesh_points = np.column_stack((X.flatten(), Y.flatten()))
                else:
                    self.mesh_points = np.column_stack((x.flatten(), y.flatten()))
                self.nx, self.ny = len(x), len(y)
                print(f"DNS grid: {self.nx} x {self.ny}")
            
            # Get velocity field (try U first, then first available key)
            field = data.get('U', data[next(iter(data.keys()))])
            data_list.append(field.flatten())
        
        self.field_data = np.column_stack(data_list)

    def _load_openfoam_data(self):
        """Load OpenFOAM data from VTK files"""
        vtk_files = sorted(glob.glob(f"{self.case_path}/VTK/*.vtk"))
        if not vtk_files:
            raise FileNotFoundError(f"No VTK files found in {self.case_path}/VTK/")
        
        data_list = []
        for i, f in enumerate(vtk_files):
            print(f"Loading OpenFOAM {i+1}/{len(vtk_files)}: {os.path.basename(f)}")
            
            reader = vtk.vtkUnstructuredGridReader()
            reader.SetFileName(f)
            reader.Update()
            output = reader.GetOutput()
            
            if i == 0:
                self.mesh_points = vtk_to_numpy(output.GetPoints().GetData())
            
            # Get velocity field (try U first, then alternatives)
            field = None
            for name in ['U', 'velocity', 'V']:
                arr = output.GetPointData().GetArray(name)
                if arr is not None:
                    field = vtk_to_numpy(arr)
                    break
            
            if field is None:
                raise ValueError(f"No velocity field found in {f}")
            
            # Use x-component for scalar analysis
            ux = field[:, 0] if field.ndim > 1 else field
            data_list.append(ux.flatten())
        
        self.field_data = np.column_stack(data_list)

    def load_pressure_data(self):
        """Load pressure data on cylinder surface"""
        try:
            if self.data_type == 'dns':
                self._load_dns_pressure()
            else:
                self._load_openfoam_pressure()
            
            # Compute statistics if data was loaded
            if self.pressure_data is not None:
                self.pressure_mean = np.mean(self.pressure_data, axis=1)
                self.pressure_rms = np.sqrt(np.mean((self.pressure_data - self.pressure_mean.reshape(-1, 1))**2, axis=1))
                
                if self.normal_data is not None:
                    self.normal_mean = np.mean(self.normal_data, axis=1)
                    self.normal_rms = np.sqrt(np.mean((self.normal_data - self.normal_mean.reshape(-1, 1))**2, axis=1))
                
                if self.tangential_data is not None:
                    self.tangential_mean = np.mean(self.tangential_data, axis=1)
                    self.tangential_rms = np.sqrt(np.mean((self.tangential_data - self.tangential_mean.reshape(-1, 1))**2, axis=1))
                
                print(f"Loaded pressure data: {self.pressure_data.shape}")
        except Exception as e:
            print(f"Error loading pressure data: {e}")

    def _load_dns_pressure(self):
        """Load DNS pressure from pwall files"""
        pwall_files = sorted(glob.glob(f"{self.case_path}/pwall*.npz"))
        if not pwall_files:
            print("No DNS pressure files found")
            return
        
        pressure_list, normal_list, tangential_list = [], [], []
        
        for i, f in enumerate(pwall_files):
            data = np.load(f)
            
            if i == 0:  # Setup theta from first file
                theta = data.get('angles', data.get('theta', 
                    np.linspace(0, 2*np.pi, len(data.get('pressure', [])))))
                self.pressure_theta = np.degrees((theta + np.pi) % (2*np.pi))
            
            pressure_list.append(data['pressure'])
            if 'u_normal' in data:
                normal_list.append(data['u_normal'])
            if 'u_tangential' in data:
                tangential_list.append(data['u_tangential'])
        
        self.pressure_data = np.column_stack(pressure_list)
        if normal_list:
            self.normal_data = np.column_stack(normal_list)
        if tangential_list:
            self.tangential_data = np.column_stack(tangential_list)

    def _load_openfoam_pressure(self):
        """Load OpenFOAM pressure from cylinder VTK files"""
        cylinder_files = sorted(glob.glob(f"{self.case_path}/VTK/cylinder/cylinder_*.vtk"))
        if not cylinder_files:
            print("No OpenFOAM cylinder files found")
            return
        
        pressure_list = []
        
        for i, f in enumerate(cylinder_files):
            # Try both readers
            for reader_class in [vtk.vtkPolyDataReader, vtk.vtkUnstructuredGridReader]:
                reader = reader_class()
                reader.SetFileName(f)
                reader.Update()
                output = reader.GetOutput()
                if output.GetNumberOfPoints() > 0:
                    break
            else:
                continue  # Skip if neither reader worked
            
            points = vtk_to_numpy(output.GetPoints().GetData())
            
            # Get pressure array
            pressure_arr = None
            for name in ['p', 'pressure', 'P']:
                pressure_arr = output.GetPointData().GetArray(name)
                if pressure_arr is not None:
                    break
            
            if pressure_arr is None:
                continue
            
            pressure = vtk_to_numpy(pressure_arr)
            
            if i == 0:  # Setup theta ordering from first file
                theta_rad = np.arctan2(points[:, 1], points[:, 0])
                theta_degrees = np.degrees((theta_rad + np.pi) % (2*np.pi))
                self.cylinder_sort_idx = np.argsort(theta_degrees)
                self.pressure_theta = theta_degrees[self.cylinder_sort_idx]
            
            pressure_list.append(pressure[self.cylinder_sort_idx])
        
        if pressure_list:
            self.pressure_data = np.column_stack(pressure_list)

    def interpolate_to_dns_grid(self, data, dns_grid_shape):
        """Interpolate data to DNS grid"""
        if self.data_type == 'dns':
            # Reshape DNS data to grid
            n_points = min(len(data), dns_grid_shape[0] * dns_grid_shape[1])
            return data[:n_points].reshape(dns_grid_shape[0], dns_grid_shape[1])
        else:
            # Interpolate OpenFOAM to DNS grid
            dns_x = np.linspace(np.min(self.mesh_points[:, 0]), np.max(self.mesh_points[:, 0]), dns_grid_shape[0])
            dns_y = np.linspace(np.min(self.mesh_points[:, 1]), np.max(self.mesh_points[:, 1]), dns_grid_shape[1])
            Xi, Yi = np.meshgrid(dns_x, dns_y, indexing='ij')
            
            return griddata(self.mesh_points[:, :2], data, (Xi, Yi), method='linear', fill_value=0)

    def compute_pod(self, n_modes=50):
        """Compute POD decomposition"""
        try:
            if self.field_data is None:
                raise ValueError("No data loaded")
            
            # Mean and fluctuation
            self.mean_field = np.mean(self.field_data, axis=1, keepdims=True)
            fluctuation = self.field_data - self.mean_field
            self.fluctuation_rms = np.sqrt(np.mean(fluctuation**2, axis=1))
            
            # Correlation matrix and eigendecomposition
            C = fluctuation.T @ fluctuation / (self.field_data.shape[1] - 1)
            eigenvals, eigenvecs = np.linalg.eigh(C)
            
            # Sort and filter positive eigenvalues
            idx = np.argsort(eigenvals)[::-1]
            eigenvals, eigenvecs = eigenvals[idx], eigenvecs[:, idx]
            pos_idx = eigenvals > 1e-12
            eigenvals, eigenvecs = eigenvals[pos_idx], eigenvecs[:, pos_idx]
            
            # Compute and normalize modes
            self.pod_modes = fluctuation @ eigenvecs
            for i in range(self.pod_modes.shape[1]):
                norm = np.linalg.norm(self.pod_modes[:, i])
                if norm > 1e-12:
                    self.pod_modes[:, i] /= norm
            
            # Limit modes and compute energy
            if n_modes:
                n_modes = min(n_modes, self.pod_modes.shape[1])
                self.pod_modes = self.pod_modes[:, :n_modes]
                eigenvals = eigenvals[:n_modes]
            
            self.energy_content = eigenvals / np.sum(eigenvals) * 100
            print(f"POD complete: {self.pod_modes.shape[1]} modes")
            
        except Exception as e:
            print(f"POD computation failed: {e}")
            raise

def safe_plot_contour(ax, x, y, data, title, levels=20, cmap='viridis'):
    """Safely create contour plot with error handling"""
    try:
        if np.all(np.isnan(data)):
            data = np.zeros_like(data)
        
        vmin, vmax = np.nanmin(data), np.nanmax(data)
        if vmin == vmax:
            vmax = vmin + 1e-10
        
        levels_array = np.linspace(vmin, vmax, levels)
        c = ax.contourf(x, y, data, levels=levels_array, cmap=cmap)
        ax.set_title(title)
        ax.set_aspect('equal')
        plt.colorbar(c, ax=ax)
        return c
    except Exception as e:
        print(f"Error plotting {title}: {e}")
        ax.text(0.5, 0.5, f"Plot Error:\n{title}", ha='center', va='center', transform=ax.transAxes)

def plot_comparison(dns_pod, of_pod):
    """Main comparison plotting function"""
    os.makedirs('results', exist_ok=True)
    
    # Energy comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    n = min(10, len(dns_pod.energy_content), len(of_pod.energy_content))
    
    ax1.semilogy(range(1, n+1), dns_pod.energy_content[:n], 'bo-', label='DNS')
    ax1.semilogy(range(1, n+1), of_pod.energy_content[:n], 'rs-', label='OpenFOAM')
    ax1.set_xlabel('Mode'), ax1.set_ylabel('Energy %'), ax1.legend(), ax1.grid()
    
    ax2.plot(range(1, n+1), np.cumsum(dns_pod.energy_content[:n]), 'bo-', label='DNS')
    ax2.plot(range(1, n+1), np.cumsum(of_pod.energy_content[:n]), 'rs-', label='OpenFOAM')
    ax2.set_xlabel('Mode'), ax2.set_ylabel('Cumulative Energy %'), ax2.legend(), ax2.grid()
    
    plt.tight_layout()
    plt.savefig('results/energy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Mean flow and fluctuation comparison
    if dns_pod.nx and dns_pod.ny:
        fig, axes = plt.subplots(2, 2, figsize=(16, 8))
        
        nx, ny = dns_pod.nx, dns_pod.ny
        x_dns = dns_pod.mesh_points[:nx*ny, 0].reshape(nx, ny)
        y_dns = dns_pod.mesh_points[:nx*ny, 1].reshape(nx, ny)
        
        # Mean flows
        dns_mean = dns_pod.interpolate_to_dns_grid(dns_pod.mean_field.flatten(), (nx, ny))
        of_mean = of_pod.interpolate_to_dns_grid(of_pod.mean_field.flatten(), (nx, ny))
        
        safe_plot_contour(axes[0,0], x_dns, y_dns, dns_mean, 'DNS Mean Flow')
        safe_plot_contour(axes[0,1], x_dns, y_dns, of_mean, 'OpenFOAM Mean Flow')
        
        # RMS fluctuations
        dns_rms = dns_pod.interpolate_to_dns_grid(dns_pod.fluctuation_rms, (nx, ny))
        of_rms = of_pod.interpolate_to_dns_grid(of_pod.fluctuation_rms, (nx, ny))
        
        safe_plot_contour(axes[1,0], x_dns, y_dns, dns_rms, 'DNS RMS Fluctuation', cmap='plasma')
        safe_plot_contour(axes[1,1], x_dns, y_dns, of_rms, 'OpenFOAM RMS Fluctuation', cmap='plasma')
        
        plt.tight_layout()
        plt.savefig('results/flow_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # Pressure comparison
    if dns_pod.pressure_data is not None and of_pod.pressure_data is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(dns_pod.pressure_theta, dns_pod.pressure_mean, 'b-', label='DNS', linewidth=2)
        ax1.plot(of_pod.pressure_theta, of_pod.pressure_mean, 'r--', label='OpenFOAM', linewidth=2)
        ax1.set_xlabel('Theta (degrees)'), ax1.set_ylabel('Mean Pressure')
        ax1.set_title('Mean Pressure'), ax1.grid(), ax1.legend()
        
        ax2.plot(dns_pod.pressure_theta, dns_pod.pressure_rms, 'b-', label='DNS', linewidth=2)
        ax2.plot(of_pod.pressure_theta, of_pod.pressure_rms, 'r--', label='OpenFOAM', linewidth=2)
        ax2.set_xlabel('Theta (degrees)'), ax2.set_ylabel('RMS Pressure')
        ax2.set_title('RMS Pressure'), ax2.grid(), ax2.legend()
        
        plt.tight_layout()
        plt.savefig('results/pressure_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # DNS Cylinder Surface Velocities (Normal and Tangential)
    if (dns_pod.normal_data is not None and dns_pod.tangential_data is not None and
        dns_pod.normal_mean is not None and dns_pod.tangential_mean is not None):
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Mean velocities
        axes[0, 0].plot(dns_pod.pressure_theta, dns_pod.normal_mean, 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Theta (degrees)')
        axes[0, 0].set_ylabel('Mean Normal Velocity')
        axes[0, 0].set_title('DNS Mean Normal Velocity on Cylinder Surface')
        axes[0, 0].grid(True)
        
        axes[0, 1].plot(dns_pod.pressure_theta, dns_pod.tangential_mean, 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Theta (degrees)')
        axes[0, 1].set_ylabel('Mean Tangential Velocity')
        axes[0, 1].set_title('DNS Mean Tangential Velocity on Cylinder Surface')
        axes[0, 1].grid(True)
        
        # RMS velocities
        axes[1, 0].plot(dns_pod.pressure_theta, dns_pod.normal_rms, 'b-', linewidth=2)
        axes[1, 0].set_xlabel('Theta (degrees)')
        axes[1, 0].set_ylabel('RMS Normal Velocity')
        axes[1, 0].set_title('DNS RMS Normal Velocity on Cylinder Surface')
        axes[1, 0].grid(True)
        
        axes[1, 1].plot(dns_pod.pressure_theta, dns_pod.tangential_rms, 'g-', linewidth=2)
        axes[1, 1].set_xlabel('Theta (degrees)')
        axes[1, 1].set_ylabel('RMS Tangential Velocity')
        axes[1, 1].set_title('DNS RMS Tangential Velocity on Cylinder Surface')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('results/dns_cylinder_surface_velocities.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Print statistics
        print(f"\n=== DNS Cylinder Surface Velocity Statistics ===")
        print(f"Normal Velocity - Mean: {np.mean(dns_pod.normal_mean):.6f}, RMS: {np.mean(dns_pod.normal_rms):.6f}")
        print(f"Tangential Velocity - Mean: {np.mean(dns_pod.tangential_mean):.6f}, RMS: {np.mean(dns_pod.tangential_rms):.6f}")
        print(f"Max Normal RMS: {np.max(dns_pod.normal_rms):.6f} at θ = {dns_pod.pressure_theta[np.argmax(dns_pod.normal_rms)]:.1f}°")
        print(f"Max Tangential RMS: {np.max(dns_pod.tangential_rms):.6f} at θ = {dns_pod.pressure_theta[np.argmax(dns_pod.tangential_rms)]:.1f}°")
    
    print("Analysis complete! Check results/ directory for plots:")
    print("- energy_comparison.png: POD energy spectra")
    print("- flow_comparison.png: Mean flow and RMS fluctuation fields") 
    print("- pressure_comparison.png: Pressure comparison on cylinder surface")
    print("- dns_cylinder_surface_velocities.png: DNS normal/tangential velocities on cylinder")

if __name__ == "__main__":
    try:
        print("=== DNS Analysis ===")
        dns = POD('/users/sbrw610/sharedscratch/DNS_Cylinder/results', 'dns')
        dns.load_data()
        dns.load_pressure_data()
        dns.compute_pod(10)
        
        print("\n=== OpenFOAM Analysis ===")
        of = POD('/users/sbrw610/sharedscratch/openFoam/cylinder2DLES', 'openfoam')
        of.load_data()
        of.load_pressure_data()
        of.compute_pod(10)
        
        print("\n=== Comparison ===")
        plot_comparison(dns, of)
        
    except Exception as e:
        print(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()